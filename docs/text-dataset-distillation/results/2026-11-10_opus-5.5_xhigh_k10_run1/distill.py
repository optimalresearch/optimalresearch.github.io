"""Text dataset distillation for few-shot BERT fine-tuning.

Pipeline:
  1. Fine-tune a bert-base-uncased teacher on (a time-bounded subsample of) the training set.
  2. Score a candidate pool with the teacher (probabilities + [CLS] embeddings).
  3. Single-text tasks: build each distilled sample by packing many real, teacher-verified
     examples of one class into a single sequence of up to `max_len` tokens.
     Pair tasks: pick diverse representatives (k-means medoids in teacher space).
  4. Labels: hard class or teacher soft labels (averaged over the packed members).
"""

from __future__ import annotations

import json
import math
import os
import random
import time

import numpy as np

CFG = {
    "time_limit": 15 * 60,
    "safety": 150,  # seconds kept in reserve
    "teacher_max_tokens": 256,
    "teacher_bs": 32,
    "teacher_lr": 5e-5,
    "teacher_epochs": 2.0,
    "teacher_max_steps": 2500,
    "teacher_min_steps": 300,
    "teacher_time": 240,
    "pool_per_class": 4000,
    "single_mode": "pack",  # pack | kmeans | random
    "pair_mode": "kmeans",
    "pack_conf": 0.5,  # min teacher prob of the true class for packed members
    "single_label": "soft",  # hard | soft
    "pair_label": "soft",
    "kmeans_minconf": 0.5,
    "T": 1.0,
    "alloc": "prior",
    "select": True,
    "val_size": 1000,
    "n_cands": 8,
    "max_seeds_per_round": 6,
    "pair_variants": [["kmeans", "soft"], ["kmeans", "hard"]],
    "single_variants": [["pack", "soft"]],
}
if os.environ.get("DISTILL_CFG"):
    CFG.update(json.loads(os.environ["DISTILL_CFG"]))


def _now():
    return time.monotonic()


def _quota(n, C, prior, alloc):
    if alloc == "prior":
        w = np.asarray(prior, dtype=np.float64)
    elif alloc == "sqrt":
        w = np.sqrt(prior)
    else:
        w = np.ones(C)
    w = w / w.sum()
    q = np.floor(w * n).astype(int)
    floor = max(1, int(round(0.3 * n / C))) if n >= C else 0
    q = np.maximum(q, floor)
    while q.sum() > n:
        q[np.argmax(q)] -= 1
    while q.sum() < n:
        q[np.argmax(w * n - q)] += 1
    return [int(v) for v in q]


class _Teacher:
    def __init__(self, num_classes, device):
        import torch
        from transformers import AutoModelForSequenceClassification

        self.torch = torch
        self.device = device
        self.C = num_classes
        self.model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=num_classes).to(device)

    def _pad(self, id_lists):
        torch = self.torch
        L = max(len(x) for x in id_lists)
        x = torch.zeros(len(id_lists), L, dtype=torch.long)
        m = torch.zeros(len(id_lists), L, dtype=torch.long)
        tt = torch.zeros(len(id_lists), L, dtype=torch.long)
        for j, ids in enumerate(id_lists):
            x[j, : len(ids)] = torch.tensor(ids)
            m[j, : len(ids)] = 1
            try:
                sep = ids.index(102)
            except ValueError:
                sep = len(ids)
            tt[j, sep + 1 : len(ids)] = 1
        return x.to(self.device), m.to(self.device), tt.to(self.device)

    def fit(self, ids, labels, steps, bs, lr, time_budget, seed):
        torch = self.torch
        import torch.nn.functional as F
        from transformers import get_scheduler

        rng = np.random.RandomState(seed)
        torch.manual_seed(seed)
        model = self.model
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        sch = get_scheduler("linear", opt, num_warmup_steps=int(0.06 * steps), num_training_steps=steps)
        t0 = _now()
        y = np.asarray(labels)
        perm = []
        for step in range(steps):
            if len(perm) < bs:
                perm = list(rng.permutation(len(ids)))
            bi, perm = perm[:bs], perm[bs:]
            x, m, tt = self._pad([ids[i] for i in bi])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                logits = model(input_ids=x, attention_mask=m, token_type_ids=tt).logits
            loss = F.cross_entropy(logits.float(), torch.tensor(y[bi], device=self.device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            if _now() - t0 > time_budget:
                break
        model.eval()

    def infer(self, ids, bs=256):
        torch = self.torch
        order = np.argsort([len(x) for x in ids])
        logits = np.zeros((len(ids), self.C), dtype=np.float32)
        cls = np.zeros((len(ids), self.model.config.hidden_size), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(ids), bs):
                bi = order[s : s + bs]
                x, m, tt = self._pad([ids[i] for i in bi])
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    out = self.model(input_ids=x, attention_mask=m, token_type_ids=tt, output_hidden_states=True)
                logits[bi] = out.logits.float().cpu().numpy()
                cls[bi] = out.hidden_states[-1][:, 0].float().cpu().numpy()
        return logits, cls


def _softmax(z, T=1.0):
    z = z / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def _kmeans_medoids(E, k, rng, iters=30):
    """Simple cosine k-means (k-means++ init); return indices of medoids."""
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    n = len(E)
    if n <= k:
        return list(range(n))
    centers = [rng.randint(n)]
    d2 = 1 - E @ E[centers[0]]
    for _ in range(1, k):
        p = np.maximum(d2, 0) + 1e-12
        c = rng.choice(n, p=p / p.sum())
        centers.append(c)
        d2 = np.minimum(d2, 1 - E @ E[c])
    Cm = E[centers].copy()
    for _ in range(iters):
        assign = np.argmax(E @ Cm.T, axis=1)
        for j in range(k):
            mem = E[assign == j]
            if len(mem):
                v = mem.mean(0)
                Cm[j] = v / (np.linalg.norm(v) + 1e-8)
    assign = np.argmax(E @ Cm.T, axis=1)
    med = []
    used = set()
    for j in range(k):
        mem = np.where(assign == j)[0]
        if len(mem) == 0:
            continue
        order = mem[np.argsort(-(E[mem] @ Cm[j]))]
        for i in order:
            if i not in used:
                med.append(int(i))
                used.add(int(i))
                break
    # fill if empty clusters
    rest = [i for i in rng.permutation(n) if i not in used]
    while len(med) < k and rest:
        med.append(int(rest.pop()))
    return med


class _StudentSim:
    """Replica of the scoring student's recipe, used to rank candidate D's on held-out data."""

    def __init__(self, num_classes, device):
        import torch
        from transformers import AutoModelForSequenceClassification

        self.torch = torch
        self.C = num_classes
        self.device = device
        self.model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=num_classes).to(device)
        self.init_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def _pad(self, id_lists):
        torch = self.torch
        L = max(len(x) for x in id_lists)
        L = (L + 7) // 8 * 8
        x = torch.zeros(len(id_lists), L, dtype=torch.long)
        m = torch.zeros(len(id_lists), L, dtype=torch.long)
        tt = torch.zeros(len(id_lists), L, dtype=torch.long)
        for j, ids in enumerate(id_lists):
            x[j, : len(ids)] = torch.tensor(ids)
            m[j, : len(ids)] = 1
            try:
                sep = ids.index(102)
            except ValueError:
                sep = len(ids)
            tt[j, sep + 1 : len(ids)] = 1
        return x.to(self.device), m.to(self.device), tt.to(self.device)

    def train_eval(self, ids, labels, seed, val_ids, val_y, steps=200, lr=1e-4):
        torch = self.torch
        import torch.nn.functional as F
        from transformers import get_scheduler

        model = self.model
        model.load_state_dict(self.init_state)
        g = torch.Generator().manual_seed(10_000 + seed)
        model.classifier.weight.data.copy_(torch.randn(model.classifier.weight.shape, generator=g) * 0.02)
        model.classifier.bias.data.zero_()
        torch.manual_seed(10_000 + seed)
        model.train()
        no_decay = ["bias", "LayerNorm.weight"]
        groups = [
            {"params": [p for n_, p in model.named_parameters() if not any(nd in n_ for nd in no_decay)], "weight_decay": 0.01},
            {"params": [p for n_, p in model.named_parameters() if any(nd in n_ for nd in no_decay)], "weight_decay": 0.0},
        ]
        try:
            opt = torch.optim.AdamW(groups, lr=lr, fused=True)
        except Exception:
            opt = torch.optim.AdamW(groups, lr=lr)
        sch = get_scheduler("cosine", optimizer=opt, num_warmup_steps=steps * 0.5, num_training_steps=steps)
        n = len(ids)
        bs = min(64, n)
        Y = torch.tensor(np.asarray(labels, dtype=np.float16).astype(np.float32), device=self.device)
        rng = np.random.RandomState(seed)
        full = None
        if bs == n:
            full = self._pad(ids)
        queue = []
        for _ in range(steps):
            if full is not None:
                x, m, tt = full
                yb = Y
            else:
                if not queue:
                    perm = rng.permutation(n)
                    queue = [perm[s : s + bs] for s in range(0, n - bs + 1, bs)]
                bi = queue.pop(0)
                x, m, tt = self._pad([ids[i] for i in bi])
                yb = Y[torch.as_tensor(bi, device=self.device)]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, attention_mask=m, token_type_ids=tt).logits
            loss = F.cross_entropy(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        model.eval()
        correct = 0
        order = np.argsort([len(v) for v in val_ids])
        with torch.no_grad():
            for s in range(0, len(val_ids), 256):
                bi = order[s : s + 256]
                x, m, tt = self._pad([val_ids[i] for i in bi])
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    pred = model(input_ids=x, attention_mask=m, token_type_ids=tt).logits.argmax(-1).cpu().numpy()
                correct += int((pred == val_y[bi]).sum())
        return correct / len(val_ids)


def _successive_halving(n_cands, run, deadline, est_time, seeds_per_round=2):
    """run(k, seed) -> score. All alive candidates are scored on the same seeds (common random numbers).
    Each round keeps the better half. Returns (index of best candidate, scores)."""
    scores = [[] for _ in range(n_cands)]
    alive = list(range(n_cands))
    leader = 0
    next_seed = 0
    t_run = est_time
    while len(alive) > 1:
        need = len(alive) * seeds_per_round * t_run
        if _now() + need > deadline:
            if not any(scores):  # cannot afford a full round: score as many candidates as fit, 1 seed each
                fit = int((deadline - _now()) / max(t_run, 1e-3))
                if fit < 2:
                    return leader, scores
                alive = alive[:fit]
                seeds_per_round = 1
            else:
                break
        complete = True
        for s in range(next_seed, next_seed + seeds_per_round):
            for k in alive:
                if _now() + t_run > deadline + 5:
                    complete = False
                    break
                t0 = _now()
                scores[k].append(run(k, s))
                t_run = 0.5 * t_run + 0.5 * (_now() - t0)
            if not complete:
                break
        if not complete:
            break
        next_seed += seeds_per_round
        alive.sort(key=lambda k: -np.mean(scores[k]))
        leader = alive[0]
        alive = alive[: max(1, (len(alive) + 1) // 2)] if len(alive) > 2 else alive[:1]
    return (alive[0] if len(alive) == 1 else leader), scores


def _truncate_to_fit(tok, ta, tb, max_len):
    """Cut text(s) at token boundaries so that the encoded length is <= max_len."""
    for _ in range(20):
        if tb is None:
            enc = tok(ta, truncation=True, max_length=max_len, return_offsets_mapping=True)
            offs = [o for o in enc["offset_mapping"] if o[1] > 0]
            ta = ta[: offs[-1][1]] if offs else ta[:1]
            if len(tok(ta)["input_ids"]) <= max_len:
                return ta, tb
            max_len -= 2
        else:
            enc = tok(ta, tb, truncation="longest_first", max_length=max_len, return_offsets_mapping=True)
            seq = enc.sequence_ids()
            ea = [o[1] for o, s_ in zip(enc["offset_mapping"], seq) if s_ == 0]
            eb = [o[1] for o, s_ in zip(enc["offset_mapping"], seq) if s_ == 1]
            ta = ta[: max(ea)] if ea else ta[:1]
            tb = tb[: max(eb)] if eb else tb[:1]
            if len(tok(ta, tb)["input_ids"]) <= max_len:
                return ta, tb
            max_len -= 2
    return ta, tb


def distill(train, num_classes: int, n_distilled_samples: int, max_len: int, seed: int) -> list[dict]:
    t_start = _now()
    deadline = t_start + CFG["time_limit"] - CFG["safety"]
    rng = np.random.RandomState(seed)
    random.seed(seed)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    C = num_classes
    n = n_distilled_samples
    pair = "text_b" in train.column_names
    A = list(train["text_a"])
    B = list(train["text_b"]) if pair else None
    Y = np.asarray(train["label"], dtype=np.int64)
    N = len(A)

    def valid_text(i):
        return isinstance(A[i], str) and A[i].strip() and (not pair or (isinstance(B[i], str) and B[i].strip()))

    def n_tokens(ta, tb=None):
        return len(tok(ta, tb)["input_ids"]) if tb is not None else len(tok(ta)["input_ids"])

    prior = np.bincount(Y, minlength=C).astype(np.float64)
    prior = prior / prior.sum()
    quota = _quota(n, C, prior, CFG["alloc"])

    # ---------------- candidate pool (per class subsample) ----------------
    pool = []
    for c in range(C):
        idx = np.where(Y == c)[0]
        idx = rng.permutation(idx)[: CFG["pool_per_class"]]
        pool += [int(i) for i in idx if valid_text(i)]
    pool = np.array(pool)

    def encode(indices, max_tokens):
        ta = [A[i] for i in indices]
        if pair:
            tb = [B[i] for i in indices]
            return tok(ta, tb, truncation="longest_first", max_length=max_tokens)["input_ids"]
        return tok(ta, truncation=True, max_length=max_tokens)["input_ids"]

    pool_full_len = np.array([len(x) for x in encode(pool, 100000)])
    fits = pool_full_len <= max_len
    if fits.mean() >= 0.5:
        pool, pool_full_len = pool[fits], pool_full_len[fits]
    else:  # long-text dataset: truncate examples so they fit
        for p in np.where(~fits)[0]:
            i = int(pool[p])
            ta, tb = _truncate_to_fit(tok, A[i], B[i] if pair else None, max_len)
            A[i] = ta
            if pair:
                B[i] = tb
            pool_full_len[p] = n_tokens(ta, tb)
        ok = (pool_full_len <= max_len) & np.array([valid_text(int(i)) for i in pool])
        pool, pool_full_len = pool[ok], pool_full_len[ok]

    # ---------------- teacher ----------------
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    P = None
    emb = None
    if device == "cuda":
        tmax = min(CFG["teacher_max_tokens"], max_len)
        epochs_steps = int(math.ceil(CFG["teacher_epochs"] * N / CFG["teacher_bs"]))
        steps = int(min(CFG["teacher_max_steps"], max(CFG["teacher_min_steps"], epochs_steps)))
        n_train = min(N, steps * CFG["teacher_bs"])
        tr_idx = rng.permutation(N)[:n_train]
        tr_idx = np.array([i for i in tr_idx if valid_text(i)])
        tr_ids = encode(tr_idx, tmax)
        teacher = _Teacher(C, device)
        remaining = deadline - _now()
        budget = min(CFG["teacher_time"], max(30.0, 0.5 * remaining))
        teacher.fit(tr_ids, Y[tr_idx], steps, CFG["teacher_bs"], CFG["teacher_lr"], budget, seed)
        logits, emb = teacher.infer(encode(pool, tmax))
        P = _softmax(logits, CFG["T"])
        del teacher
        torch.cuda.empty_cache()
    if P is None:
        P = np.eye(C)[Y[pool]]
    conf = P[np.arange(len(pool)), Y[pool]]

    mode = CFG["pair_mode"] if pair else CFG["single_mode"]
    label_mode = CFG["pair_label"] if pair else CFG["single_label"]

    used_global = set()

    def build(rng, mode, label_mode):
        def make_label(members, c):
            used_global.update(int(pool[p]) for p in members)
            if label_mode == "hard":
                return int(c)
            q = P[members].mean(0).astype(np.float64)
            q = q / q.sum()
            return [float(v) for v in q]

        dprime = []
        for c in range(C):
            k = quota[c]
            if k == 0:
                continue
            cls_pos = np.where(Y[pool] == c)[0]  # positions in pool
            if len(cls_pos) == 0:
                continue
            good = cls_pos[conf[cls_pos] >= (CFG["pack_conf"] if mode == "pack" else CFG["kmeans_minconf"])]
            if len(good) < k:
                good = cls_pos[np.argsort(-conf[cls_pos])][: max(k, len(good))]
            if mode == "pack" and not pair:
                own = list(rng.permutation(good))
                cap = min(max_len, CFG.get("pack_len", 100000)) - 2
                bins = [[] for _ in range(k)]
                fill = [0] * k
                for j in range(k):  # seed each bin with one own-class example
                    if own:
                        p = own.pop()
                        bins[j].append(p)
                        fill[j] += pool_full_len[p] - 2
                f = CFG.get("mix_frac", 0.0)
                if f > 0:
                    others = list(rng.permutation(np.where((Y[pool] != c) & (conf >= CFG["pack_conf"]))[0]))
                    order = []
                    while own or others:
                        if others and (rng.rand() < f or not own):
                            order.append(others.pop())
                        else:
                            order.append(own.pop())
                else:
                    order = own
                for p in order:
                    l = pool_full_len[p] - 2
                    j = int(np.argmin(fill))  # bin with most free space
                    if fill[j] + l + 1 <= cap:
                        bins[j].append(p)
                        fill[j] += l + 1
                    if min(fill) >= cap - 8:
                        break
                for members in bins:
                    if not members:
                        continue
                    members = list(members)
                    while True:
                        text = " ".join(A[pool[p]] for p in members)
                        if n_tokens(text) <= max_len or len(members) == 1:
                            break
                        members.pop()
                    dprime.append({"text_a": text, "label": make_label(members, c)})
            else:
                if mode == "kmeans" and emb is not None:
                    med = _kmeans_medoids(emb[good], k, rng)
                    sel = [good[m] for m in med]
                else:
                    sel = list(rng.choice(good, size=min(k, len(good)), replace=False))
                for p in sel:
                    i = pool[p]
                    r = {"text_a": A[i]}
                    if pair:
                        r["text_b"] = B[i]
                    r["label"] = make_label([p], c)
                    dprime.append(r)
        return dprime[:n]

    best = build(rng, mode, label_mode)
    if not CFG.get("select") or device != "cuda" or _now() > deadline - 60:
        return best

    # ---------------- simulation-based selection among candidates ----------------
    try:
        variants = CFG["pair_variants"] if pair else CFG["single_variants"]
        cands = [best]
        k = 0
        while len(cands) < CFG["n_cands"]:
            m_, l_ = variants[k % len(variants)]
            k += 1
            cands.append(build(np.random.RandomState(seed * 1000 + k), m_, l_))
        # validation set: random training examples (natural class distribution) unused by any candidate
        rest = []
        for i in np.random.RandomState(seed + 7).permutation(N):
            if int(i) not in used_global and valid_text(int(i)):
                rest.append(int(i))
                if len(rest) >= CFG["val_size"]:
                    break
        rest = np.array(rest)
        if len(rest) < 100:
            return best
        val_ids = encode(rest, min(512, max_len))
        val_y = Y[rest]
        sim = _StudentSim(C, device)

        def to_sim(d):
            ids = [tok(r["text_a"], r["text_b"])["input_ids"] if pair else tok(r["text_a"])["input_ids"] for r in d]
            labs = np.stack([np.asarray(r["label"], dtype=np.float64) if isinstance(r["label"], list) else np.eye(C)[r["label"]] for r in d])
            return ids, labs

        cand_sim = [to_sim(d) for d in cands]
        t0 = _now()
        sim.train_eval(*cand_sim[0], 0, val_ids[:50], val_y[:50])  # warm-up + timing
        t_run = _now() - t0

        def run(ci, s):
            return sim.train_eval(*cand_sim[ci], s, val_ids, val_y)

        n_runs = (deadline - 15 - _now()) / max(t_run, 1e-3)
        per_round, m_ = 0, len(cands)
        while m_ > 1:
            per_round += m_
            m_ = (m_ + 1) // 2 if m_ > 2 else 1
        spr = int(max(1, min(CFG["max_seeds_per_round"], n_runs // max(per_round, 1))))
        idx, scores = _successive_halving(len(cands), run, deadline - 15, t_run, spr)
        if os.environ.get("DISTILL_DEBUG"):
            print("selection", idx, [round(float(np.mean(x)), 4) if x else None for x in scores], flush=True)
        return cands[idx]
    except Exception as e:  # never fail because of the optional selection stage
        if os.environ.get("DISTILL_DEBUG"):
            import traceback

            traceback.print_exc()
        return best
