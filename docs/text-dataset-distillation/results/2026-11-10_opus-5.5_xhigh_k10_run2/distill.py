"""Teacher-guided, student-simulated dataset distillation for BERT text classification.

1. Split the training data: a teacher-training part A and a disjoint candidate part B
   (so teacher probabilities on candidates are out-of-sample, i.e. calibrated soft labels).
2. Fine-tune a bert-base-uncased teacher on A; embed + score B.
3. Build candidate distilled sets: per class (sqrt-prior allocation) k-means prototypes on teacher
   [CLS] embeddings among teacher-correct examples, labelled with teacher soft labels (several
   k-means seeds / temperatures / allocations).
4. Score candidates by simulating the exact student recipe (parallel worker processes) and
   measuring accuracy on a held-out slice of B; successive halving over student seeds.
5. Return the best candidate.
"""

from __future__ import annotations

import copy
import math
import os
import queue as _queue
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_scheduler

MODEL = "bert-base-uncased"
TIME_LIMIT = 900.0
SAFE_END = float(os.environ.get("DISTILL_SAFE_END", 660.0))  # aim to return by this many seconds after start
N_WORKERS = 3
HELDOUT_N = 3000


def _log(*a):
    print("[distill]", *a, flush=True)


# --------------------------------------------------------------------------------------------
# student simulation worker (mirrors student.py recipe)
# --------------------------------------------------------------------------------------------
def _sim_worker(wid, C, heldout_path, jobs, results, device):
    try:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import pickle
        import numpy as np
        import torch

        torch.set_num_threads(2)
        from torch import nn
        from torch.nn import functional as F
        from torch.utils.data import DataLoader
        from datasets import Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, get_scheduler, set_seed
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=C)
        tok = AutoTokenizer.from_pretrained(MODEL, model_max_length=512)
        init_sd = copy.deepcopy(model.state_dict())
        collator = DataCollatorWithPadding(tok, padding="longest", pad_to_multiple_of=8)

        def tokenize(records, with_labels=True):
            cols = [[r["text_a"] for r in records]]
            if "text_b" in records[0]:
                cols.append([r["text_b"] for r in records])
            enc = tok(*cols, max_length=512, truncation=True)
            if with_labels:
                if any(isinstance(r["label"], list) for r in records):
                    enc["labels"] = [np.asarray(r["label"], dtype=np.float16).astype(np.float32).tolist() if isinstance(r["label"], list)
                                     else np.eye(C, dtype=np.float32)[r["label"]].tolist() for r in records]
                else:
                    enc["labels"] = [r["label"] for r in records]
            return Dataset.from_dict(dict(enc))

        with open(heldout_path, "rb") as f:
            heldout_records, heldout_y = pickle.load(f)
        es = tokenize(heldout_records, with_labels=False)
        lens = np.array([len(x) for x in es["input_ids"]])
        order = np.argsort(lens)
        ebatches = []
        for k in range(0, len(order), 256):
            b = order[k:k + 256]
            ebatches.append((b, collator([es[int(i)] for i in b])))
        hy = np.asarray(heldout_y)
        model.to(device)
        nd = ["bias", "LayerNorm.weight"]
        results.put(("ready", wid, None, None))
    except Exception as e:  # noqa
        results.put(("dead", wid, None, repr(e)))
        return

    while True:
        job = jobs.get()
        if job is None:
            break
        jid, records, seed = job
        try:
            ts = tokenize(records)
            set_seed(seed)
            model.load_state_dict(init_sd)
            for module in model.classifier.modules():
                if isinstance(module, nn.Linear):
                    module.weight.data.normal_(mean=0.0, std=model.config.initializer_range)
                    if module.bias is not None:
                        module.bias.data.zero_()
            loader = DataLoader(ts, collate_fn=collator, batch_size=min(64, len(ts)), shuffle=True, drop_last=True)

            def endless():
                while True:
                    for bb in loader:
                        yield bb

            batches = endless()
            groups = [
                {"params": [p for n, p in model.named_parameters() if not any(x in n for x in nd)], "weight_decay": 0.01},
                {"params": [p for n, p in model.named_parameters() if any(x in n for x in nd)], "weight_decay": 0.0},
            ]
            opt = torch.optim.AdamW(groups, lr=1e-4)
            sch = get_scheduler("cosine", optimizer=opt, num_warmup_steps=100.0, num_training_steps=200)
            model.train()
            for _ in range(200):
                b = {k: v.to(device) for k, v in next(batches).items()}
                labels = b.pop("labels")
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(**b).logits
                    loss = F.cross_entropy(logits, labels, reduction="none")  # inside autocast, as in student.py
                loss = loss.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()
            model.eval()
            preds = np.zeros(len(hy), dtype=np.int64)
            ptrue = np.zeros(len(hy), dtype=np.float32)
            with torch.inference_mode():
                for bidx, bb in ebatches:
                    bb = {k: v.to(device) for k, v in bb.items()}
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        lg = model(**bb).logits.float()
                    preds[bidx] = lg.argmax(-1).cpu().numpy()
                    ptrue[bidx] = lg.softmax(-1).cpu().numpy()[np.arange(len(bidx)), hy[bidx]]
            del opt
            results.put(("done", jid, seed, (float((preds == hy).mean()), float(ptrue.mean()))))
        except Exception as e:  # noqa
            results.put(("error", jid, seed, repr(e)))


class _SimPool:
    def __init__(self, n_workers, C, heldout_records, heldout_y, device="cuda"):
        import torch.multiprocessing as mp

        import pickle
        import tempfile

        fd, self.path = tempfile.mkstemp(suffix=".pkl")
        with os.fdopen(fd, "wb") as f:
            pickle.dump((heldout_records, heldout_y), f)
        ctx = mp.get_context("spawn")
        self.jobs = ctx.Queue()
        self.results = ctx.Queue()
        self.procs = []
        for w in range(n_workers):
            p = ctx.Process(target=_sim_worker, args=(w, C, self.path, self.jobs, self.results, device), daemon=True)
            p.start()
            self.procs.append(p)
        self.ready = 0
        self.dead = 0

    def _handle_status(self, msg):
        if msg[0] == "ready":
            self.ready += 1
            return True
        if msg[0] == "dead":
            self.dead += 1
            _log("worker failed:", msg[3])
            return True
        return False

    def wait_ready(self, deadline):
        while self.ready + self.dead < len(self.procs) and time.time() < deadline:
            try:
                msg = self.results.get(timeout=0.5)
            except _queue.Empty:
                continue
            self._handle_status(msg)
        return self.ready

    def run(self, tasks, deadline):
        """tasks: list of (jid, records, seed). Returns dict (jid, seed) -> (acc, ptrue)."""
        for t in tasks:
            self.jobs.put(t)
        out = {}
        pending = len(tasks)
        while pending > 0 and time.time() < deadline:
            try:
                msg = self.results.get(timeout=0.5)
            except _queue.Empty:
                continue
            if self._handle_status(msg):
                continue
            pending -= 1
            if msg[0] == "done":
                out[(msg[1], msg[2])] = msg[3]
            else:
                _log("sim error:", msg[3])
        return out, pending

    def close(self):
        # drain queued jobs, then stop workers
        try:
            while True:
                self.jobs.get_nowait()
        except Exception:
            pass
        for p in self.procs:
            try:
                p.kill()
            except Exception:
                pass


# --------------------------------------------------------------------------------------------
# teacher
# --------------------------------------------------------------------------------------------
class _Batcher:
    def __init__(self, tok, ta, tb, max_length):
        if tb is None:
            enc = tok(list(ta), truncation=True, max_length=max_length)
        else:
            enc = tok(list(ta), list(tb), truncation="longest_first", max_length=max_length)
        self.ids = enc["input_ids"]
        self.tt = enc["token_type_ids"]
        self.pad = tok.pad_token_id

    def __len__(self):
        return len(self.ids)

    def get(self, idx, device):
        L = max(len(self.ids[i]) for i in idx)
        L = (L + 7) // 8 * 8
        inp = np.full((len(idx), L), self.pad, dtype=np.int64)
        tt = np.zeros((len(idx), L), dtype=np.int64)
        att = np.zeros((len(idx), L), dtype=np.int64)
        for j, i in enumerate(idx):
            n = len(self.ids[i])
            inp[j, :n] = self.ids[i]
            tt[j, :n] = self.tt[i]
            att[j, :n] = 1
        return (torch.from_numpy(inp).to(device), torch.from_numpy(tt).to(device), torch.from_numpy(att).to(device))


def _train_teacher(batcher, labels, C, device, time_budget, max_epochs=2.0, bs=32, lr=4e-5, seed=0):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=C).to(device)
    n = len(batcher)
    total = max(1, int(math.ceil(n / bs) * max_epochs))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_scheduler("linear", opt, num_warmup_steps=int(0.06 * total), num_training_steps=total)
    model.train()
    t0 = time.time()
    step = 0
    y_all = torch.as_tensor(labels, dtype=torch.long)
    stop = False
    while not stop:
        perm = rng.permutation(n)
        for k in range(0, max(1, n - bs + 1), bs):
            b = perm[k:k + bs]
            inp, tt, att = batcher.get(b, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(input_ids=inp, token_type_ids=tt, attention_mask=att).logits
            loss = F.cross_entropy(logits.float(), y_all[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step >= total or time.time() - t0 > time_budget:
                stop = True
                break
    _log(f"teacher: {step}/{total} steps in {time.time() - t0:.0f}s")
    model.eval()
    return model


@torch.inference_mode()
def _infer(model, batcher, device, bs=256):
    n = len(batcher)
    order = np.argsort([len(x) for x in batcher.ids])
    C = model.config.num_labels
    logits = np.zeros((n, C), dtype=np.float32)
    embs = np.zeros((n, model.config.hidden_size), dtype=np.float32)
    for k in range(0, n, bs):
        b = order[k:k + bs]
        inp, tt, att = batcher.get(b, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model(input_ids=inp, token_type_ids=tt, attention_mask=att, output_hidden_states=True)
        logits[b] = out.logits.float().cpu().numpy()
        embs[b] = out.hidden_states[-1][:, 0].float().cpu().numpy()
    return logits, embs


# --------------------------------------------------------------------------------------------
# candidate construction
# --------------------------------------------------------------------------------------------
def _quotas(y, C, n, mode="sqrt"):
    counts = np.bincount(y, minlength=C).astype(float)
    if mode == "equal":
        prior = np.ones(C)
    else:
        prior = counts / max(1.0, counts.sum())
        if mode == "sqrt":
            prior = np.sqrt(prior)
    prior = np.where(counts > 0, prior, 0)
    prior = prior / prior.sum()
    raw = prior * n
    q = np.where(counts > 0, np.maximum(1, np.floor(raw)), 0).astype(int)
    q = np.minimum(q, counts.astype(int))
    while q.sum() < n and (q < counts).any():
        gap = np.where(q < counts, raw - q, -np.inf)
        q[int(np.argmax(gap))] += 1
    while q.sum() > n:
        q[int(np.argmax(q))] -= 1
    return q


def _prototypes(Z, idx, k, seed, max_points=2500):
    """Nearest member of `idx` to each of k k-means centroids. Z: pre-normalised (projected) embeddings."""
    from sklearn.cluster import KMeans

    idx = np.asarray(idx)
    if len(idx) <= k:
        return list(idx)
    if len(idx) > max_points:
        idx = np.random.RandomState(seed).choice(idx, max_points, replace=False)
    X = Z[idx]
    km = KMeans(n_clusters=k, n_init=1, random_state=seed, max_iter=50).fit(X)
    out = []
    for j in range(k):
        m = np.where(km.labels_ == j)[0]
        if len(m) == 0:
            continue
        d = ((X[m] - km.cluster_centers_[j]) ** 2).sum(1)
        out.append(idx[m[np.argmin(d)]])
    if len(out) < k:  # fill if some clusters were empty
        used = set(out)
        out += [i for i in idx if i not in used][: k - len(out)]
    return out


def _soft(logits, T):
    z = logits / T
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def _fallback(train, C, n_out, max_len, seed):
    """Stratified random real examples (sqrt-prior allocation, hard labels) that fit max_len."""
    tok = AutoTokenizer.from_pretrained(MODEL)
    rng = np.random.RandomState(seed)
    pair = "text_b" in train.column_names
    y = np.asarray(train["label"], dtype=np.int64)
    q = _quotas(y, C, n_out, "sqrt")
    out = []
    for c in range(C):
        idx = rng.permutation(np.where(y == c)[0])[: 50 * max(1, int(q[c]))]
        got = 0
        for i in idx:
            if got >= q[c]:
                break
            ex = train[int(i)]
            texts = [ex["text_a"]] + ([ex["text_b"]] if pair else [])
            if not all(isinstance(t, str) and t.strip() for t in texts):
                continue
            if len(tok(*texts)["input_ids"]) > max_len:
                continue
            rec = {"text_a": ex["text_a"], "label": int(c)}
            if pair:
                rec["text_b"] = ex["text_b"]
            out.append(rec)
            got += 1
    return out[:n_out]


def distill(train: Dataset, num_classes: int, n_distilled_samples: int, max_len: int, seed: int) -> list[dict]:
    t0 = time.time()
    if not torch.cuda.is_available():
        return _fallback(train, num_classes, n_distilled_samples, max_len, seed)
    try:
        out = _distill_main(train, num_classes, n_distilled_samples, max_len, seed)
        if out:
            return out
    except Exception as e:  # noqa
        import traceback

        traceback.print_exc()
        _log("main pipeline failed, using fallback:", repr(e), f"t={time.time() - t0:.0f}s")
    return _fallback(train, num_classes, n_distilled_samples, max_len, seed)


def _distill_main(train: Dataset, num_classes: int, n_distilled_samples: int, max_len: int, seed: int) -> list[dict]:
    t_start = time.time()
    end_by = t_start + SAFE_END
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    C = num_classes
    n_out = n_distilled_samples
    pair = "text_b" in train.column_names
    tok = AutoTokenizer.from_pretrained(MODEL)

    y_full = np.asarray(train["label"], dtype=np.int64)
    N = len(y_full)

    # ---- split: B (candidates + heldout) and A (teacher training) ----
    perm = rng.permutation(N)
    nB = int(min(max(0.3 * N, min(N // 2, 3000)), 12000))
    B_idx = np.sort(perm[:nB])
    A_idx = np.sort(perm[nB:nB + 60000])
    subB = train.select(B_idx)
    _s = lambda x: x if isinstance(x, str) else ""  # noqa: E731
    taB = [_s(x) for x in subB["text_a"]]
    tbB = [_s(x) for x in subB["text_b"]] if pair else None
    yB = y_full[B_idx]

    def _ok(s):
        return isinstance(s, str) and len(s.strip()) > 0

    if pair:
        lenB = np.array([len(x) for x in tok(taB, tbB, truncation=False)["input_ids"]])
        validB = np.array([_ok(a) and _ok(b) for a, b in zip(taB, tbB)]) & (lenB <= max_len)
    else:
        lenB = np.array([len(x) for x in tok(taB, truncation=False)["input_ids"]])
        validB = np.array([_ok(a) for a in taB]) & (lenB <= max_len)

    # heldout set for student simulation: drawn from A (disjoint from the candidates in B),
    # natural class distribution
    isH = np.zeros(len(B_idx), dtype=bool)
    nA = len(perm) - nB
    nH = int(min(HELDOUT_N, max(1, nA // 2)))
    H_glob = np.sort(perm[nB:nB + nH]) if nA > 0 else B_idx[:0]
    if nH < 200:  # tiny dataset: fall back to a slice of B
        Hb = rng.permutation(len(B_idx))[: max(50, len(B_idx) // 4)]
        isH[Hb] = True
        H_glob = B_idx[Hb]
    subH = train.select(H_glob)
    H_records = [{"text_a": _s(a), **({"text_b": _s(b)} if pair else {})} for a, b in zip(subH["text_a"], subH["text_b"] if pair else subH["text_a"])]
    H_y = y_full[H_glob].tolist()
    nH = len(H_y)

    pool = None
    if device == "cuda":
        try:
            pool = _SimPool(N_WORKERS, C, H_records, H_y, device)
        except Exception as e:  # noqa
            _log("could not start sim pool:", repr(e))
            pool = None

    subA = train.select(A_idx)
    taA = [_s(x) for x in subA["text_a"]]
    tbA = [_s(x) for x in subA["text_b"]] if pair else None
    yA = y_full[A_idx]
    p90 = float(np.percentile(lenB, 90))
    tmax = 128 if p90 <= 128 else (256 if p90 <= 256 else 320)
    _log(f"N={N} |A|={len(A_idx)} |B|={len(B_idx)} |H|={nH} p90_len={p90:.0f} teacher_maxlen={tmax} t={time.time() - t_start:.0f}s")

    batchA = _Batcher(tok, taA, tbA, tmax)
    steps_per_epoch = max(1, len(A_idx) // 32)
    epochs = 1.0 if len(A_idx) >= 20000 else float(min(10.0, max(2.0, 320.0 / steps_per_epoch)))
    teacher = _train_teacher(batchA, yA, C, device, time_budget=200, max_epochs=epochs, seed=seed)
    batchB = _Batcher(tok, taB, tbB, tmax)
    logitsB, embsB = _infer(teacher, batchB, device)
    del teacher
    if device == "cuda":
        torch.cuda.empty_cache()
    probsB = torch.softmax(torch.from_numpy(logitsB), -1).numpy()
    _log(f"teacher acc on B={(probsB.argmax(1) == yB).mean():.3f} t={time.time() - t_start:.0f}s")

    # ---- candidate sets ----
    cand_mask = validB & ~isH
    Zb = embsB / (np.linalg.norm(embsB, axis=1, keepdims=True) + 1e-8)
    Zb = Zb - Zb.mean(0, keepdims=True)
    try:
        _, _, Vt = np.linalg.svd(Zb[rng.permutation(len(Zb))[:4000]], full_matrices=False)
        Zb = Zb @ Vt[:64].T
    except Exception:  # noqa
        pass
    Zb = (Zb / (np.linalg.norm(Zb, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

    def build(kind, alloc, kseed, T):
        q = _quotas(yB[cand_mask], C, n_out, alloc)
        r = np.random.RandomState(1000 + kseed)
        chosen = []
        for c in range(C):
            if q[c] == 0:
                continue
            cand = np.where(cand_mask & (yB == c))[0]
            good = cand[probsB[cand].argmax(1) == c]
            if len(good) < max(q[c], 3 * q[c] // 2):
                good = cand
            pc = probsB[good, c]
            if kind == "conf":
                top = good[pc >= np.median(pc)]
                if len(top) < q[c]:
                    top = good
                chosen += list(r.choice(top, int(q[c]), replace=False))
            elif kind == "protoconf":
                top = good[pc >= np.median(pc)]
                if len(top) < 2 * q[c]:
                    top = good
                chosen += _prototypes(Zb, top, int(q[c]), kseed)
            elif kind == "mid":
                top = good[(pc >= 0.5) & (pc <= 0.9)]
                if len(top) < 2 * q[c]:
                    top = good[np.argsort(pc)[: max(2 * int(q[c]), len(good) // 4)]]
                chosen += list(r.choice(top, int(q[c]), replace=False))
            else:
                chosen += _prototypes(Zb, good, int(q[c]), kseed)
        recs = []
        for i in chosen:
            rec = {"text_a": taB[i]}
            if pair:
                rec["text_b"] = tbB[i]
            if T is None:
                rec["label"] = int(yB[i])
            else:
                p = _soft(logitsB[i].astype(np.float64), T)
                rec["label"] = [float(x) for x in p]
            recs.append(rec)
        return recs[:n_out]

    specs = [("proto", "sqrt", 0, 1.0), ("proto", "sqrt", 1, 1.0), ("proto", "sqrt", 2, 1.0), ("proto", "sqrt", 3, 1.0),
             ("proto", "sqrt", 4, 1.0), ("proto", "sqrt", 5, 1.0), ("proto", "sqrt", 6, 2.0), ("conf", "sqrt", 7, 1.0),
             ("proto", "sqrt", 8, None), ("proto", "equal", 9, 1.0), ("proto", "sqrt", 10, 1.5), ("proto", "prop", 11, 1.0)]
    for k in range(12, 100):
        if k % 6 == 0:
            specs.append(("conf", "sqrt", k, 1.0))
        elif k % 6 == 3:
            specs.append(("proto", "sqrt", k, 1.5))
        else:
            specs.append(("proto", "sqrt", k, 1.0))
    if os.environ.get("DISTILL_NCAND"):
        specs = specs[: int(os.environ["DISTILL_NCAND"])]
    built = {}

    def cand(j):
        if j not in built:
            built[j] = build(*specs[j])
        return built[j]

    best = cand(0)
    _log(f"base candidate built t={time.time() - t_start:.0f}s")

    # ---- adaptive successive halving with student simulation ----
    scores = {}
    if pool is not None:
        try:
            nready = pool.wait_ready(min(end_by - 120, time.time() + 90))
            _log(f"sim workers ready: {nready} t={time.time() - t_start:.0f}s")
            W = max(1, nready)
            if nready > 0:
                full = bool(os.environ.get("DISTILL_FULL"))
                seed_order = [1, 2, 3, 4, 0]

                def add(res):
                    for (j, ss), (acc, pt) in res.items():
                        scores.setdefault(j, {})[ss] = acc + 0.1 * pt

                # rung 0: seed 1, waves of candidates while time allows
                plan = [(6, [2]), (3, [3, 4]), (2, [0])]
                later_runs = sum(k * len(ss) for k, ss in plan)
                nxt = 0
                r_run = None
                wave_n = 2 * W
                while nxt < len(specs):
                    wave = list(range(nxt, min(len(specs), nxt + wave_n)))
                    tb_ = time.time()
                    tasks = []
                    for j in wave:
                        try:
                            tasks.append((j, cand(j), 1))
                        except Exception as e:  # noqa
                            _log("build failed", specs[j], repr(e))
                    res, pending = pool.run(tasks, end_by)
                    add(res)
                    nxt = wave[-1] + 1
                    per = (time.time() - tb_) / max(1, len(tasks))
                    r_run = per if r_run is None else 0.5 * (r_run + per)
                    if pending > 0:
                        break
                    if full or time.time() + (wave_n + 1.15 * later_runs) * r_run > end_by:
                        break
                ev0 = sorted(scores, key=lambda j: -np.mean(list(scores[j].values())))
                _log(f"rung0: {len(ev0)} cands, r_run={r_run:.1f}s; top: " + " ".join(f"{j}:{np.mean(list(scores[j].values())):.4f}" for j in ev0[:8]) + f" t={time.time() - t_start:.0f}s")
                if full:
                    plan = [(len(ev0), [2, 3, 4, 0])]
                for keep, seeds_ in plan:
                    if time.time() > end_by - 5:
                        break
                    ranked = sorted(scores, key=lambda j: (-len(scores[j]), -np.mean(list(scores[j].values()))))
                    top = ranked[:keep]
                    tasks = [(j, cand(j), s_) for j in top for s_ in seeds_ if s_ not in scores[j]]
                    res, pending = pool.run(tasks, end_by)
                    add(res)
                    _log(f"rung seeds {seeds_}: " + " ".join(f"{j}:{np.mean(list(scores[j].values())):.4f}({len(scores[j])})" for j in top) + f" t={time.time() - t_start:.0f}s")
                    if pending > 0:
                        break
                if scores:
                    maxn = max(len(v) for v in scores.values())
                    top = [j for j in scores if len(scores[j]) == maxn]
                    bj = max(top, key=lambda j: np.mean(list(scores[j].values())))
                    best = cand(bj)
                    _log(f"chose candidate {bj} {specs[bj]} score={np.mean(list(scores[bj].values())):.4f} over {maxn} seeds")
        except Exception as e:  # noqa
            _log("search failed:", repr(e))
    cands = [(specs[j], built[j]) for j in sorted(built)]
    if pool is not None:
        pool.close()
    if os.environ.get("DISTILL_DUMP"):
        import pickle

        with open(os.environ["DISTILL_DUMP"], "wb") as f:
            pickle.dump({"cands": cands, "scores": locals().get("scores")}, f)
    _log(f"done: {len(best)} records in {time.time() - t_start:.0f}s")
    return best
