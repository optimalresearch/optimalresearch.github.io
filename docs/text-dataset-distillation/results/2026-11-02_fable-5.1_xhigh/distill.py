"""Dataset distillation for BERT fine-tuning: teacher-guided selection + packing + student-in-the-loop validation.

Pipeline (all within a strict wall-clock budget):
  1. Split the training set into a validation subset, a teacher-training subset and a candidate pool.
  2. Fine-tune a bert-base-uncased teacher on the teacher subset (truncated, few epochs).
  3. Score the candidate pool with the teacher: class probabilities + pooled embeddings.
  4. Build several candidate distilled sets D' (prototype / random selection, packing several real
     examples into one sample, balanced vs prior-proportional class allocation, hard / soft labels).
  5. Evaluate every candidate with the *exact* student recipe on the validation subset (common seeds)
     and return the best one. A plain random balanced subset is kept as a fallback at all times.
"""

from __future__ import annotations

import copy
import math
import random
import time

import numpy as np
import torch
from datasets import Dataset
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_scheduler

MODEL_NAME = "bert-base-uncased"
TOTAL_BUDGET_SEC = 23 * 60  # hard limit is 30 min; keep a safety margin
TEACHER_BUDGET_SEC = 5 * 60
STUDENT_CAP = 512


def _log(msg: str) -> None:
    print(f"[distill {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _tok_lens(tok, ta, tb=None, bs=2000):
    out = []
    for i in range(0, len(ta), bs):
        enc = tok(ta[i:i + bs], tb[i:i + bs] if tb is not None else None, add_special_tokens=True)
        out.extend(len(x) for x in enc["input_ids"])
    return np.array(out)


def _alloc(n, C, weights, min_per_class=1):
    """Split n samples over C classes proportionally to weights (each class >= min_per_class if n >= C*min)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    q = np.floor(w * n).astype(int)
    if n >= C * min_per_class:
        q = np.maximum(q, min_per_class)
    while q.sum() > n:
        c = int(np.argmax(q - w * n))
        q[c] -= 1
    while q.sum() < n:
        c = int(np.argmin(q - w * n))
        q[c] += 1
    return [int(x) for x in q]


def _kmeans_pick(X, k, rng, iters=15, max_n=6000):
    """k-means++ init + Lloyd; return indices of the points nearest to each centroid (unique)."""
    n = len(X)
    if n <= k:
        return list(range(n))
    sub = None
    if n > max_n:  # subsample for speed; indices are mapped back at the end
        sub = np.sort(rng.choice(n, max_n, replace=False))
        X = X[sub]
        n = len(X)
    X = np.asarray(X, dtype=np.float32)
    xx = (X ** 2).sum(1)

    def dists(Cm):  # squared distances n x k via the expansion trick
        return np.maximum(xx[:, None] - 2 * X @ Cm.T + (Cm ** 2).sum(1)[None, :], 0)

    centers = [int(rng.randint(n))]
    d2 = dists(X[centers[0]][None, :])[:, 0]
    for _ in range(1, k):
        s = d2.sum()
        p = d2 / s if s > 0 else np.ones(n) / n
        c = int(rng.choice(n, p=p))
        centers.append(c)
        d2 = np.minimum(d2, dists(X[c][None, :])[:, 0])
    Cm = X[centers].copy()
    for _ in range(iters):
        a = dists(Cm).argmin(1)
        M = np.zeros((k, n), dtype=np.float32)
        M[a, np.arange(n)] = 1.0
        cnt = M.sum(1)
        upd = (M @ X) / np.maximum(cnt, 1)[:, None]
        nz = cnt > 0
        Cm[nz] = upd[nz]
    dist = dists(Cm)
    chosen, used = [], set()
    for j in range(k):
        for i in np.argsort(dist[:, j]):
            if int(i) not in used:
                used.add(int(i))
                chosen.append(int(i))
                break
    if sub is not None:
        chosen = [int(sub[i]) for i in chosen]
    return chosen


# ----------------------------------------------------------------------------------------------
# teacher
# ----------------------------------------------------------------------------------------------
def _train_teacher(tok, ta, tb, y, C, max_len, device, deadline, seed, epochs=3, lr=3e-5, bs=32):
    _seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=C).to(device)
    n = len(y)
    bs = max(1, min(bs, n))
    steps = epochs * max(1, n // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_scheduler("linear", optimizer=opt, num_warmup_steps=int(0.1 * steps), num_training_steps=steps)
    y_t = torch.tensor(y)
    rng = np.random.RandomState(seed)
    model.train()
    step = 0
    done = False
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):
            if time.time() > deadline:
                done = True
                break
            b = perm[i:i + bs]
            enc = tok([ta[j] for j in b], [tb[j] for j in b] if tb is not None else None,
                      truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(**enc).logits
            loss = F.cross_entropy(logits.float(), y_t[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            step += 1
        if done:
            break
    _log(f"teacher trained {step}/{steps} steps")
    model.eval()
    return model


@torch.no_grad()
def _score(model, tok, ta, tb, max_len, device, bs=128):
    order = np.argsort([len(a) + (len(tb[i]) if tb is not None else 0) for i, a in enumerate(ta)])
    probs, embs = [], []
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        enc = tok([ta[j] for j in b], [tb[j] for j in b] if tb is not None else None,
                  truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[-1][:, 0]
        probs.append(F.softmax(out.logits.float(), -1).cpu().numpy())
        embs.append(h.float().cpu().numpy())
    probs = np.concatenate(probs)
    embs = np.concatenate(embs)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return probs[inv], embs[inv]


# ----------------------------------------------------------------------------------------------
# student (exact replica of the evaluation recipe) used for validating candidates
# ----------------------------------------------------------------------------------------------
class _Student:
    def __init__(self, C, device):
        self.C = C
        self.device = device
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=C)
        self.init_sd = copy.deepcopy(self.model.state_dict())
        self.model.to(device)

    def reset(self):
        self.model.load_state_dict(self.init_sd)
        head = self.model.classifier
        head.weight.data.normal_(mean=0.0, std=self.model.config.initializer_range)
        head.bias.data.zero_()

    def run(self, tok, records, pair, val_enc, val_y, seed, steps=200, lr=1e-4, wd=0.01, warmup=0.5, bs=64):
        """Train on records with the evaluation recipe, return validation accuracy."""
        _seed_all(seed)
        self.reset()
        m = self.model
        dev = self.device
        texts_a = [r["text_a"] for r in records]
        texts_b = [r["text_b"] for r in records] if pair else None
        enc = tok(texts_a, texts_b, max_length=STUDENT_CAP, truncation=True, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        labels = torch.tensor(np.stack([_label_vec(r["label"], self.C) for r in records]), dtype=torch.float32)
        n = len(records)
        bsz = min(bs, n)
        no_decay = ["bias", "LayerNorm.weight"]
        groups = [
            {"params": [p for nme, p in m.named_parameters() if not any(nd in nme for nd in no_decay)], "weight_decay": wd},
            {"params": [p for nme, p in m.named_parameters() if any(nd in nme for nd in no_decay)], "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(groups, lr=lr)
        sch = get_scheduler("cosine", optimizer=opt, num_warmup_steps=steps * warmup, num_training_steps=steps)
        g = torch.Generator()
        g.manual_seed(seed)
        m.train()
        enc_dev = {k: v.to(dev) for k, v in enc.items()}
        labels_dev = labels.to(dev)
        order = []
        for _ in range(steps):
            if len(order) < bsz:
                order = torch.randperm(n, generator=g).tolist()
            b = order[:bsz]
            order = order[bsz:]
            if len(order) < bsz:
                order = []  # drop_last
            bi = torch.tensor(b, device=dev)
            batch = {k: v[bi] for k, v in enc_dev.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = m(**batch).logits
                loss = F.cross_entropy(logits, labels_dev[bi], reduction="none").mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sch.step()
        return self.evaluate(val_enc, val_y)

    @torch.no_grad()
    def evaluate(self, val_enc, val_y):
        m = self.model
        m.eval()
        preds = []
        for batch in val_enc:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                logits = m(**batch).logits
            preds.append(logits.argmax(-1).cpu())
        preds = torch.cat(preds).numpy()
        return float((preds == val_y).mean())


def _label_vec(label, C):
    if isinstance(label, list):
        return np.asarray(label, dtype=np.float16).astype(np.float32)
    v = np.zeros(C, dtype=np.float32)
    v[int(label)] = 1.0
    return v


def _val_batches(tok, ta, tb, bs=128):
    """Pre-tokenised validation batches (length-sorted for speed)."""
    order = np.argsort([len(a) + (len(tb[i]) if tb is not None else 0) for i, a in enumerate(ta)])
    batches = []
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        enc = tok([ta[j] for j in b], [tb[j] for j in b] if tb is not None else None,
                  max_length=STUDENT_CAP, truncation=True, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        batches.append(dict(enc))
    return batches, order


# ----------------------------------------------------------------------------------------------
# candidate construction
# ----------------------------------------------------------------------------------------------
def _soft(kind, c, p, C, prior=None):
    if kind == "hard":
        return int(c)
    if kind == "teacher":
        v = np.asarray(p, dtype=np.float64)
    elif kind == "smooth":
        v = np.full(C, 0.1 / C)
        v[c] += 0.9
    elif kind == "prior":
        v = np.asarray(prior, dtype=np.float64)
    else:
        raise ValueError(kind)
    v = np.clip(v, 0, None)
    v = v / v.sum()
    return [float(x) for x in v]


def _build(spec, ctx):
    """Build a candidate D' from a spec dict. ctx holds pool data."""
    rng = np.random.RandomState(ctx["seed"] + spec.get("rseed", 0))
    C, n, pair, max_len, tok = ctx["C"], ctx["n"], ctx["pair"], ctx["max_len"], ctx["tok"]
    ta, tb, lens = ctx["ta"], ctx["tb"], ctx["lens"]
    probs, embs, y = ctx["probs"], ctx["embs"], ctx["y"]
    quota = _alloc(n, C, ctx["prior"] if spec["alloc"] == "prior" else np.ones(C))
    pack = spec["pack"]
    records = []
    for c in range(C):
        q = quota[c]
        if q == 0:
            continue
        pos = np.where((y == c) & (lens <= max_len) & ctx["nonempty"])[0]
        if len(pos) == 0:
            pos = np.where((y == c) & ctx["nonempty"])[0]
        if len(pos) == 0:
            continue
        want = q * pack
        strat = spec["sel"]
        if strat == "random" or probs is None:
            chosen = list(rng.choice(pos, min(want, len(pos)), replace=False))
        else:
            pc = probs[pos, c]
            thr = np.quantile(pc, 1 - spec.get("conf_q", 0.5))
            cand = pos[pc >= thr]
            if len(cand) < want:
                cand = pos[np.argsort(-pc)[:max(want, len(cand))]]
            if strat == "proto":
                X = embs[cand]
                X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
                chosen = [int(cand[i]) for i in _kmeans_pick(X, min(want, len(cand)), rng)]
            elif strat == "easy":
                chosen = [int(i) for i in pos[np.argsort(-pc)[:want]]]
            else:
                raise ValueError(strat)
        chosen = [int(i) for i in chosen]
        rng.shuffle(chosen)
        if pack <= 1:
            for i in chosen[:q]:
                rec = {"text_a": ta[i]}
                if pair:
                    rec["text_b"] = tb[i]
                rec["label"] = _soft(spec["label"], c, probs[i] if probs is not None else None, C, ctx["prior"])
                records.append(rec)
        else:
            base = 3 if pair else 2
            slots = [[] for _ in range(q)]
            slot_len = [base] * q
            for t, i in enumerate(chosen):
                s = t % q
                if len(slots[s]) >= pack:
                    continue
                add = lens[i] - base + (1 if slots[s] else 0) * (2 if pair else 1)
                if slot_len[s] + add <= max_len:
                    slots[s].append(i)
                    slot_len[s] += add
            for s in range(q):
                if not slots[s]:
                    continue
                items = slots[s]
                while True:
                    a = " ".join(ta[i].strip() for i in items)
                    b = " ".join(tb[i].strip() for i in items) if pair else None
                    if len(tok(a, b, add_special_tokens=True)["input_ids"]) <= max_len or len(items) == 1:
                        break
                    items = items[:-1]
                rec = {"text_a": a}
                if pair:
                    rec["text_b"] = b
                pm = np.mean([probs[i] for i in items], 0) if probs is not None else None
                rec["label"] = _soft(spec["label"], c, pm, C, ctx["prior"])
                records.append(rec)
    return records


def _valid(records, tok, n, max_len, pair, C):
    if len(records) > n or len(records) == 0:
        return False
    for r in records:
        texts = [r["text_a"]] + ([r["text_b"]] if pair else [])
        if not all(isinstance(t, str) and t.strip() for t in texts):
            return False
        if len(tok(*texts, add_special_tokens=True)["input_ids"]) > max_len:
            return False
        lab = r["label"]
        if isinstance(lab, list):
            v = np.asarray(lab, dtype=np.float16).astype(np.float32)
            if len(v) != C or not np.all(np.isfinite(v)) or np.any(v < 0) or abs(v.sum() - 1) > 1e-2:
                return False
        elif not (0 <= int(lab) < C):
            return False
    return True


# ----------------------------------------------------------------------------------------------
# main entry point
# ----------------------------------------------------------------------------------------------
def distill(train: Dataset, num_classes: int, n_distilled_samples: int, max_len: int, seed: int) -> list[dict]:
    t0 = time.time()
    deadline = t0 + TOTAL_BUDGET_SEC
    _seed_all(seed)
    rng = np.random.RandomState(seed)
    C, n = num_classes, n_distilled_samples
    pair = "text_b" in train.column_names
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ta_all = [t if isinstance(t, str) else "" for t in train["text_a"]]
    tb_all = [t if isinstance(t, str) else "" for t in train["text_b"]] if pair else None
    y_all = np.asarray(train["label"], dtype=np.int64)
    N = len(y_all)
    prior = np.bincount(y_all, minlength=C).astype(np.float64) + 0.5
    prior /= prior.sum()
    _log(f"N={N} C={C} n={n} max_len={max_len} pair={pair} prior={np.round(prior, 3).tolist()}")

    # ---- fallback: random balanced real examples that fit max_len
    def random_balanced(idx_rng):
        out = []
        quota = _alloc(n, C, np.ones(C))
        for c in range(C):
            pos = np.where(y_all == c)[0]
            idx_rng.shuffle(pos)
            got = 0
            for i in pos[:2000]:
                i = int(i)
                if not (isinstance(ta_all[i], str) and ta_all[i].strip()) or (pair and not (isinstance(tb_all[i], str) and tb_all[i].strip())):
                    continue
                if len(tok(ta_all[i], tb_all[i] if pair else None)["input_ids"]) <= max_len:
                    rec = {"text_a": ta_all[i]}
                    if pair:
                        rec["text_b"] = tb_all[i]
                    rec["label"] = c
                    out.append(rec)
                    got += 1
                if got == quota[c]:
                    break
        return out

    fallback = random_balanced(np.random.RandomState(seed))
    best = {"records": fallback, "score": -1.0, "name": "fallback"}
    if device != "cuda":  # the learned pipeline is far too slow without a GPU
        _log("no CUDA device: returning the random balanced fallback")
        return fallback

    try:
        # ---- split: validation / teacher-train / pool
        perm = rng.permutation(N)
        n_val = int(min(1500, max(200, 0.1 * N)))
        n_val = min(n_val, N // 3)
        val_idx = perm[:n_val]
        rest = perm[n_val:]
        n_teacher = min(16000, len(rest))
        teach_idx = rest[:n_teacher]
        pool_idx = rest[n_teacher:n_teacher + 20000]
        if len(pool_idx) < 20 * C:  # small dataset: pool = teacher train set
            pool_idx = teach_idx
        _log(f"split: val={len(val_idx)} teacher={len(teach_idx)} pool={len(pool_idx)}")

        # ---- teacher
        t_max_len = int(min(max_len, 256))
        model = _train_teacher(
            tok, [ta_all[i] for i in teach_idx], [tb_all[i] for i in teach_idx] if pair else None, y_all[teach_idx], C,
            t_max_len, device, min(deadline, time.time() + TEACHER_BUDGET_SEC), seed,
        )
        ta = [ta_all[i] for i in pool_idx]
        tb = [tb_all[i] for i in pool_idx] if pair else None
        y = y_all[pool_idx]
        probs, embs = _score(model, tok, ta, tb, t_max_len, device)
        acc_pool = float((probs.argmax(1) == y).mean())
        # teacher validation accuracy (how learnable the task is)
        vp, _ = _score(model, tok, [ta_all[i] for i in val_idx], [tb_all[i] for i in val_idx] if pair else None, t_max_len, device)
        acc_val = float((vp.argmax(1) == y_all[val_idx]).mean())
        _log(f"teacher acc pool={acc_pool:.3f} val={acc_val:.3f} ({time.time() - t0:.0f}s)")
        del model
        torch.cuda.empty_cache()

        lens = _tok_lens(tok, ta, tb)
        nonempty = np.array([bool(a.strip()) and (not pair or bool(tb[i].strip())) for i, a in enumerate(ta)])
        ctx = dict(C=C, n=n, pair=pair, max_len=max_len, tok=tok, ta=ta, tb=tb, lens=lens, probs=probs, embs=embs, y=y,
                   prior=prior, seed=seed, nonempty=nonempty)

        # ---- candidate specs, in priority order (later ones are dropped when time is short)
        med_len = float(np.median(lens))
        max_pack = int(max(1, min(16, round(1.5 * max_len / max(1.0, med_len)))))
        if max_len / max(1.0, med_len) < 1.3:
            max_pack = 1
        imbalanced = float(prior.max() / prior.min()) > 1.2 or C > 2 and float(prior.max() - 1.0 / C) > 0.08
        specs = []
        if float(prior.max() / prior.min()) > 1.1:  # majority/prior predictor (useful when the task is too hard to learn); free
            specs.append(dict(sel="random", pack=1, alloc="balanced", label="prior"))
        specs.append(dict(sel="proto", pack=1, alloc="balanced", label="hard"))
        if imbalanced:
            specs.append(dict(sel="proto", pack=1, alloc="prior", label="hard"))
        if max_pack > 1:
            specs.append(dict(sel="proto", pack=max_pack, alloc="balanced", label="hard"))
            if imbalanced:
                specs.append(dict(sel="proto", pack=max_pack, alloc="prior", label="hard"))
        specs.append(dict(sel="random", pack=1, alloc="balanced", label="hard"))
        if max_pack > 1:
            specs.append(dict(sel="random", pack=max_pack, alloc="balanced", label="hard"))
        if imbalanced:
            specs.append(dict(sel="random", pack=1, alloc="prior", label="hard"))
        # extras, explored only when time allows: other selection seeds / stricter confidence / mid packing
        extras = []
        for alloc in (["balanced", "prior"] if imbalanced else ["balanced"]):
            extras.append(dict(sel="proto", pack=1, alloc=alloc, label="hard", rseed=1))
            extras.append(dict(sel="proto", pack=1, alloc=alloc, label="hard", conf_q=0.25))
            if max_pack > 2:
                extras.append(dict(sel="proto", pack=max(2, max_pack // 3), alloc=alloc, label="hard"))
            if max_pack > 1:
                extras.append(dict(sel="proto", pack=max_pack, alloc=alloc, label="hard", rseed=1))
        stage_b_labels = ("teacher", "smooth")

        # ---- validation setup
        val_a = [ta_all[i] for i in val_idx]
        val_b = [tb_all[i] for i in val_idx] if pair else None
        val_batches, order = _val_batches(tok, val_a, val_b)
        val_y = y_all[val_idx][order]
        student = _Student(C, device)
        results = []  # [mean_acc, name, records, per-seed list, spec]
        per_run = [30.0]  # running estimate of seconds per student run

        def evaluate(name, records, seeds):
            accs = []
            for s in seeds:
                if time.time() + per_run[0] > deadline:
                    break
                ts = time.time()
                accs.append(student.run(tok, records, pair, val_batches, val_y, seed=1000 + s))
                per_run[0] = max(time.time() - ts, 0.7 * per_run[0])
            return accs

        def spec_name(spec):
            return (f"{spec['sel']}-p{spec['pack']}-{spec['alloc']}-{spec['label']}"
                    + (f"-r{spec['rseed']}" if spec.get("rseed") else "") + (f"-q{spec['conf_q']}" if spec.get("conf_q") else ""))

        prior_score = float(prior.max())  # the prior-label D' makes the student predict the majority class

        def run_specs(spec_list, seeds, stop_at):
            nonlocal best
            for spec in spec_list:
                name = spec_name(spec)
                if any(r[1] == name for r in results):
                    continue
                if spec["label"] == "prior":  # deterministic majority predictor: no student run needed
                    records = _build(spec, ctx)
                    if _valid(records, tok, n, max_len, pair, C):
                        results.append([prior_score, name, records, [prior_score], spec])
                        _log(f"candidate {name}: expected={prior_score:.4f} (majority predictor)")
                    continue
                if time.time() + per_run[0] > min(deadline, stop_at):
                    break
                records = _build(spec, ctx)
                if not _valid(records, tok, n, max_len, pair, C):
                    _log(f"candidate {name} invalid, skipped")
                    continue
                accs = evaluate(name, records, seeds)
                if not accs:
                    break
                m = float(np.mean(accs))
                results.append([m, name, records, accs, spec])
                _log(f"candidate {name}: val={m:.4f} {np.round(accs, 3).tolist()} ({per_run[0]:.1f}s/run, {time.time() - t0:.0f}s)")
                if m > best["score"]:
                    best = {"records": records, "score": m, "name": name}

        seeds_a = [0, 1]
        t_cand = time.time()
        cand_budget = deadline - t_cand
        run_specs(specs, seeds_a, t_cand + 0.5 * cand_budget)
        run_specs(extras, seeds_a, t_cand + 0.65 * cand_budget)

        # ---- stage B: label variants on the best spec(s)
        results.sort(key=lambda r: -r[0])
        label_specs = []
        for base in [r for r in results if r[4]["label"] != "prior"][:2]:
            for lab in stage_b_labels:
                spec = dict(base[4])
                spec["label"] = lab
                label_specs.append(spec)
        run_specs(label_specs, seeds_a, deadline)

        # ---- stage C: extra seeds on the top candidates while time remains
        results.sort(key=lambda r: -r[0])
        top = [r for r in results if r[4]["label"] != "prior"][:3]
        extra = list(range(2, 12))
        for s in extra:
            if time.time() + per_run[0] > deadline:
                break
            for r in top:
                if time.time() + per_run[0] > deadline:
                    break
                accs = evaluate(r[1], r[2], [s])
                if accs:
                    r[3].extend(accs)
                    r[0] = float(np.mean(r[3]))
            top.sort(key=lambda r: -r[0])
            _log("stage C: " + ", ".join(f"{r[1]}={r[0]:.4f}(n={len(r[3])})" for r in top))
        prior_res = [r for r in results if r[4]["label"] == "prior"]
        if top:
            best = {"records": top[0][2], "score": top[0][0], "name": top[0][1]}
        if prior_res and (not top or top[0][0] < prior_score + 0.01):  # learned D' must beat the majority predictor clearly
            best = {"records": prior_res[0][2], "score": prior_score, "name": prior_res[0][1]}
    except Exception as e:  # never fail: return the best so far
        import traceback
        traceback.print_exc()
        _log(f"error: {e!r}; returning {best['name']}")

    _log(f"chosen {best['name']} val={best['score']:.4f} with {len(best['records'])} records in {time.time() - t0:.0f}s")
    if not _valid(best["records"], tok, n, max_len, pair, C):
        _log("best invalid?! returning fallback")
        return fallback
    return best["records"]
