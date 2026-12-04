"""Semantic, class-conditional prototype selection for small text datasets."""

from __future__ import annotations

import random

import numpy as np
import torch
from datasets import Dataset
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from transformers import AutoModel, AutoTokenizer


def _embeddings(text_a, text_b, tokenizer, model, device):
    vectors = []
    batch_size = 128
    for start in range(0, len(text_a), batch_size):
        a = text_a[start : start + batch_size]
        b = text_b[start : start + batch_size] if text_b is not None else None
        encoded = tokenizer(a, b, padding=True, truncation=True, max_length=256, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.inference_mode():
            out = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1)
            pooled = (out * mask).sum(1) / mask.sum(1).clamp_min(1)
            pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
        vectors.append(pooled.cpu().numpy())
    return np.concatenate(vectors, axis=0) if vectors else np.empty((0, model.config.hidden_size), dtype=np.float32)


def distill(train: Dataset, num_classes: int, n_distilled_samples: int, max_len: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pair = "text_b" in train.column_names
    bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    by_class = {c: [] for c in range(num_classes)}
    for i, label in enumerate(train["label"]):
        if label in by_class:
            by_class[label].append(i)

    # A bounded random candidate pool keeps selection scalable on large splits.
    counts = np.asarray([len(by_class[c]) for c in range(num_classes)], dtype=np.float64)
    priors = counts / max(counts.sum(), 1.0)
    # Keep a uniform floor for minority coverage, while using half of the budget
    # to reflect the source label prior that accuracy is measured under.
    raw_quotas = n_distilled_samples * (0.5 / num_classes + 0.5 * priors)
    quota_values = np.floor(raw_quotas).astype(int)
    for c in np.argsort(-(raw_quotas - quota_values))[: n_distilled_samples - int(quota_values.sum())]:
        quota_values[c] += 1
    quotas = {c: int(quota_values[c]) for c in range(num_classes)}
    pool_limit = max(1200, max(quotas.values(), default=1) * 120)
    candidates = {c: [] for c in range(num_classes)}
    candidate_lengths = {c: [] for c in range(num_classes)}
    for c in range(num_classes):
        indices = by_class[c]
        rng.shuffle(indices)
        selected = []
        lengths = []
        # Check lengths in batches and stop once we have a large, unbiased candidate pool.
        scan_limit = min(len(indices), max(50000, pool_limit * 20))
        for start in range(0, scan_limit, 256):
            chunk = indices[start : min(start + 256, scan_limit)]
            aa = [train[i]["text_a"] for i in chunk]
            bb = [train[i]["text_b"] for i in chunk] if pair else None
            keep = [j for j, a in enumerate(aa)
                    if isinstance(a, str) and a.strip()
                    and (not pair or (isinstance(bb[j], str) and bb[j].strip()))]
            if len(keep) != len(chunk):
                chunk = [chunk[j] for j in keep]
                aa = [aa[j] for j in keep]
                bb = [bb[j] for j in keep] if pair else None
            if not chunk:
                continue
            toks = bert_tokenizer(aa, bb, add_special_tokens=True, truncation=False)
            for j, idx in enumerate(chunk):
                length = len(toks["input_ids"][j])
                if length <= max_len:
                    selected.append(idx)
                    lengths.append(length)
                    if len(selected) >= pool_limit:
                        break
            if len(selected) >= pool_limit:
                break
        candidates[c] = selected
        candidate_lengths[c] = lengths

    # If a class has fewer valid examples than its quota, send the unused slots
    # to classes that have more examples available.
    quotas = {c: min(quotas[c], len(candidates[c])) for c in range(num_classes)}
    unused = n_distilled_samples - sum(quotas.values())
    while unused > 0:
        available = [c for c in range(num_classes) if quotas[c] < len(candidates[c])]
        if not available:
            break
        c = max(available, key=lambda j: priors[j] / (quotas[j] + 1))
        quotas[c] += 1
        unused -= 1

    # MiniLM gives a compact semantic space for clustering. The student's own BERT
    # tokenizer remains the authority for the max_len constraint above.
    sem_name = "sentence-transformers/all-MiniLM-L6-v2"
    sem_tokenizer = AutoTokenizer.from_pretrained(sem_name, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sem_model = AutoModel.from_pretrained(sem_name, local_files_only=True).to(device).eval()
    dprime = []
    for c in range(num_classes):
        idxs = candidates[c]
        quota = quotas[c]
        if not idxs or quota <= 0:
            continue
        aa = [train[i]["text_a"] for i in idxs]
        bb = [train[i]["text_b"] for i in idxs] if pair else None
        x = _embeddings(aa, bb, sem_tokenizer, sem_model, device)
        k = min(quota, len(idxs))
        if len(idxs) <= k:
            cluster_members = [[j] for j in range(len(idxs))]
        else:
            km = MiniBatchKMeans(n_clusters=k, random_state=(int(seed) + c) % (2**32), n_init=5,
                                 batch_size=min(512, max(k * 3, 64)),
                                 init_size=len(x) if pair else None, max_iter=100)
            with threadpool_limits(limits=1):
                km.fit(x)
            # Use each cluster as a small, label-homogeneous synthetic document.
            centers = km.cluster_centers_.astype(np.float32)
            costs = ((centers[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
            rows, cols = linear_sum_assignment(costs)
            assigned = np.empty(k, dtype=int)
            assigned[rows] = cols
            assigned_set = set(assigned.tolist())
            cluster_members = []
            for cluster in range(k):
                members = np.flatnonzero(km.labels_ == cluster)
                rest = [int(j) for j in members if int(j) not in assigned_set]
                rest.sort(key=lambda j: costs[cluster, j])
                cluster_members.append([int(assigned[cluster])] + rest)
        for members in cluster_members:
            pieces_a, pieces_b = [], []
            target_fraction = 0.62 if pair else 0.30
            mean_length = max(float(np.mean(candidate_lengths[c])), 1.0)
            pack_limit = min(12 if pair else 4,
                            max(1, int(np.ceil(target_fraction * max_len / mean_length))))
            for j in members[:pack_limit]:
                e = train[idxs[j]]
                next_a = " [SEP] ".join(pieces_a + [e["text_a"]])
                next_b = " [SEP] ".join(pieces_b + [e["text_b"]]) if pair else None
                if len(bert_tokenizer(next_a, next_b, add_special_tokens=True, truncation=False)["input_ids"]) > max_len:
                    continue
                pieces_a.append(e["text_a"])
                if pair:
                    pieces_b.append(e["text_b"])
            if not pieces_a:
                continue
            record = {"text_a": " [SEP] ".join(pieces_a), "label": c}
            if pair:
                record["text_b"] = " [SEP] ".join(pieces_b)
            dprime.append(record)
    return dprime[:n_distilled_samples]
