"""Teacher-guided coreset distillation.

1. Fine-tune a bert-base-uncased teacher on (a time-capped subsample of) the training set.
2. Embed a pool of training examples with the teacher ([CLS] of the last layer) and get its logits.
3. Allocate the sample budget across classes proportionally to the class frequencies.
4. Per class, select representative, teacher-agreeing examples (k-means medoids / herding).
"""

from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

try:
    _PROC_START = os.stat(f"/proc/{os.getpid()}").st_ctime
except Exception:  # pragma: no cover
    _PROC_START = time.time()
_IMPORT_TIME = time.time()
if _IMPORT_TIME - _PROC_START > 120 or _IMPORT_TIME < _PROC_START:
    _PROC_START = _IMPORT_TIME

TIME_LIMIT = 900.0
MODEL = "bert-base-uncased"


def _elapsed() -> float:
    return time.time() - _PROC_START


def _log(*a):
    msg = f"[distill {_elapsed():6.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    path = os.environ.get("DISTILL_LOG")
    if path:
        try:
            with open(path, "a") as f:
                f.write(msg + "\n")
        except OSError:
            pass


# ----------------------------------------------------------------------------------------------
# Teacher
# ----------------------------------------------------------------------------------------------

def _encode(tok, a, b, max_length):
    # cheap character-level pre-truncation: avoids tokenizing very long documents in full
    cut = max(64, max_length * 12)
    a = [x[:cut] for x in a]
    if b is not None:
        b = [x[:cut] for x in b]
    if b is None:
        return tok(a, truncation=True, max_length=max_length)
    return tok(a, b, truncation="longest_first", max_length=max_length)


def _pad(tok, enc, idx, device):
    feats = tok.pad({k: [enc[k][j] for j in idx] for k in enc.keys()}, return_tensors="pt", pad_to_multiple_of=8)
    return {k: v.to(device) for k, v in feats.items()}


def train_teacher(texts_a, texts_b, labels, num_classes, deadline, device, rng, max_length=128, bs=32, lr=3e-5,
                  max_epochs=3, max_steps=3000, min_steps=300):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_scheduler

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=num_classes).to(device)
    n = len(labels)
    # ~1 epoch (a lightly-trained teacher keeps informative embeddings and a meaningful 'agrees with label' filter),
    # but at least min_steps (up to max_epochs) for tiny datasets
    steps = min(max_steps, max(math.ceil(n / bs), min(min_steps, math.ceil(max_epochs * n / bs))))
    n_needed = min(n, steps * bs)
    order = np.concatenate([rng.permutation(n) for _ in range(max_epochs)])[: steps * bs]
    # tokenize only the examples we will see
    uniq = np.unique(order[: n_needed if max_epochs == 1 else len(order)])
    pos = {int(u): i for i, u in enumerate(uniq)}
    enc = _encode(tok, [texts_a[i] for i in uniq], None if texts_b is None else [texts_b[i] for i in uniq], max_length)
    y_all = torch.tensor(np.asarray(labels)[uniq])
    _log(f"teacher: {n} examples, {steps} steps, tokenized {len(uniq)}")

    no_decay = ["bias", "LayerNorm.weight"]
    groups = [
        {"params": [p for nm, p in model.named_parameters() if not any(nd in nm for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for nm, p in model.named_parameters() if any(nd in nm for nd in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=lr, fused=True)
    sch = get_scheduler("linear", opt, num_warmup_steps=int(0.06 * steps), num_training_steps=steps)
    model.train()
    t0 = time.time()
    for s in range(steps):
        b = [pos[int(i)] for i in order[s * bs:(s + 1) * bs]]
        feats = _pad(tok, enc, b, device)
        y = y_all[b].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**feats).logits
        loss = F.cross_entropy(out.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        if s % 200 == 0:
            _log(f"teacher step {s}/{steps} loss {loss.item():.3f}")
        if time.time() > deadline:
            _log(f"teacher deadline hit at step {s}")
            break
    _log(f"teacher trained in {time.time() - t0:.0f}s")
    model.eval()
    return model, tok


@torch.no_grad()
def teacher_infer(model, tok, texts_a, texts_b, idx, device, max_length=128, bs=256):
    enc = _encode(tok, [texts_a[i] for i in idx], None if texts_b is None else [texts_b[i] for i in idx], max_length)
    lens = np.array([len(x) for x in enc["input_ids"]])
    order = np.argsort(lens)
    C = model.config.num_labels
    logits = np.zeros((len(idx), C), np.float32)
    embs = np.zeros((len(idx), model.config.hidden_size), np.float32)
    for s in range(0, len(order), bs):
        b = order[s:s + bs]
        feats = _pad(tok, enc, b, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(**feats, output_hidden_states=True)
        logits[b] = o.logits.float().cpu().numpy()
        embs[b] = o.hidden_states[-1][:, 0].float().cpu().numpy()
    return logits, embs, lens


# ----------------------------------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------------------------------

def allocate(freq, n, min_per_class=1):
    C = len(freq)
    w = np.asarray(freq, dtype=np.float64)
    w = w / w.sum()
    q = np.floor(w * n).astype(int)
    while q.sum() < n:
        q[np.argmax(w * n - q)] += 1
    q = np.where(w > 0, np.maximum(q, min_per_class), 0)
    while q.sum() > n:
        q[np.argmax(q)] -= 1
    return q


def _kmeans_medoids(E, k, seed, iters=30):
    """Cosine k-means on GPU (k-means++ init); returns the index of the medoid of each cluster."""
    if len(E) <= k:
        return list(range(len(E)))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.tensor(E, device=dev, dtype=torch.float32)
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    n = X.shape[0]
    first = int(torch.randint(n, (1,), generator=g))
    cents = [X[first]]
    d2 = torch.full((n,), float("inf"), device=dev)
    for _ in range(1, k):
        d2 = torch.minimum(d2, ((X - cents[-1]) ** 2).sum(1))
        tot = float(d2.sum())
        if not np.isfinite(tot) or tot <= 1e-12:
            cents.append(X[int(torch.randint(n, (1,), generator=g))])
            continue
        p = (d2 / tot).clamp(min=0).cpu()
        cents.append(X[int(torch.multinomial(p, 1, generator=g))])
    Cm = torch.stack(cents)
    for _ in range(iters):
        assign = torch.cdist(X, Cm).argmin(1)
        newC = torch.zeros_like(Cm).index_add_(0, assign, X)
        cnt = torch.bincount(assign, minlength=k).float().unsqueeze(1)
        Cm = torch.where(cnt > 0, newC / cnt.clamp(min=1), Cm)
    assign = torch.cdist(X, Cm).argmin(1)
    out = []
    D = torch.cdist(X, Cm)
    for j in range(k):
        ii = torch.where(assign == j)[0]
        if len(ii) == 0:
            continue
        out.append(int(ii[D[ii, j].argmin()]))
    out = list(dict.fromkeys(out))
    if len(out) < k:  # degenerate clusters (e.g. duplicate points): top up with random distinct points
        rest = [i for i in np.random.RandomState(seed).permutation(n) if i not in set(out)]
        out += [int(i) for i in rest[: k - len(out)]]
    return out


def _herding(E, k):
    mu = E.mean(0)
    s = np.zeros_like(mu)
    sel = []
    for t in range(min(k, len(E))):
        scores = E @ (mu * (t + 1) - s)
        if sel:
            scores[sel] = -np.inf
        j = int(np.argmax(scores))
        sel.append(j)
        s += E[j]
    return sel


def select(method, embs, probs, labels, quota, seed, lens=None, max_tok=None):
    C = probs.shape[1]
    pred = probs.argmax(1)
    chosen = []
    for c in range(C):
        if quota[c] == 0:
            continue
        m = np.where((labels == c) & (pred == c))[0]
        if lens is not None and max_tok is not None:
            m = m[lens[m] <= max_tok]
        if len(m) < quota[c]:
            m = np.where(labels == c)[0]
        if len(m) == 0:
            continue
        E = embs[m] / (np.linalg.norm(embs[m], axis=1, keepdims=True) + 1e-8)
        if method == "kmeans":
            sel = _kmeans_medoids(E, quota[c], seed)
        elif method == "herd":
            sel = _herding(E, quota[c])
        else:
            raise ValueError(method)
        chosen += [int(m[j]) for j in sel]
    return chosen



# ----------------------------------------------------------------------------------------------
# Fast replica of the student recipe (for evaluating candidate D' on held-out real data)
# ----------------------------------------------------------------------------------------------

class FastStudent:
    def __init__(self, num_classes, device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.C = num_classes
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=num_classes).to(device)
        self.init_sd = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.decay = [p for n, p in self.model.named_parameters() if not ("bias" in n or "LayerNorm.weight" in n)]
        self.nodecay = [p for n, p in self.model.named_parameters() if ("bias" in n or "LayerNorm.weight" in n)]
        self.params = list(self.model.parameters())
        self.use_graphs = torch.cuda.is_available() and str(device).startswith("cuda")
        self.graphs = {}
        self.gopt = None

    def encode(self, a, b=None, max_length=512):
        kw = dict(truncation=True, max_length=max_length, padding="longest", pad_to_multiple_of=8, return_tensors="pt")
        enc = self.tok(a, b, **kw) if b is not None else self.tok(a, **kw)
        return {k: v.to(self.device) for k, v in enc.items()}

    def reset(self, seed):
        torch.manual_seed(seed)
        self.model.load_state_dict(self.init_sd)
        self.model.classifier.weight.data.normal_(0.0, 0.02)
        self.model.classifier.bias.data.zero_()

    def train(self, enc, targets, seed=0, steps=200, lr=1e-4):
        if self.use_graphs:
            try:
                return self._train_graph(enc, targets, seed, steps, lr)
            except Exception as e:  # fall back to eager execution
                _log(f"cuda graph training failed ({type(e).__name__}: {e}); using eager")
                self.use_graphs = False
                self.graphs = {}
                torch.cuda.synchronize()
        return self._train_eager(enc, targets, seed, steps, lr)

    @staticmethod
    def _lr_factor(s, steps):
        warm = steps * 0.5
        if s < warm:
            return s / max(1, warm)
        prog = (s - warm) / max(1, steps - warm)
        return max(0.0, 0.5 * (1 + math.cos(math.pi * prog)))

    def _train_eager(self, enc, targets, seed, steps, lr):
        self.reset(seed)
        m = self.model
        m.train()
        opt = torch.optim.AdamW([{"params": self.decay, "weight_decay": 0.01}, {"params": self.nodecay, "weight_decay": 0.0}],
                                lr=lr, fused=True)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: self._lr_factor(s, steps))
        tgt = targets.to(self.device)
        n = tgt.shape[0]
        bs = min(64, n)
        g = torch.Generator()
        g.manual_seed(seed)
        for s in range(steps):
            if n > bs:
                perm = torch.randperm(n, generator=g)[:bs].to(self.device)
                batch = {k: v[perm] for k, v in enc.items()}
                t = tgt[perm]
            else:
                batch, t = enc, tgt
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = m(**batch).logits
            loss = F.cross_entropy(logits.float(), t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sch.step()

    def _capture(self, n, L, C):
        if self.gopt is None:
            self.lr_t = torch.tensor(0.0, device=self.device)
            self.gopt = torch.optim.AdamW([{"params": self.decay, "weight_decay": 0.01},
                                           {"params": self.nodecay, "weight_decay": 0.0}],
                                          lr=self.lr_t, fused=True, capturable=True)
            self.pool = torch.cuda.graph_pool_handle()
        static = {"input_ids": torch.zeros(n, L, dtype=torch.long, device=self.device),
                  "token_type_ids": torch.zeros(n, L, dtype=torch.long, device=self.device),
                  "attention_mask": torch.ones(n, L, L, dtype=torch.long, device=self.device)}
        tgt = torch.zeros(n, C, device=self.device)
        tgt[:, 0] = 1
        m = self.model
        m.train()
        params = self.params
        opt = self.gopt

        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = m(**static).logits
            loss = F.cross_entropy(logits.float(), tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
            opt.step()
            opt.zero_grad(set_to_none=False)

        self.lr_t.fill_(0.0)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            step()
        self.graphs[(n, L)] = (g, static, tgt)

    def _train_graph(self, enc, targets, seed, steps, lr):
        n, L = enc["input_ids"].shape
        if n > 64:
            raise RuntimeError("graph path only supports full-batch training")
        if (n, L) not in self.graphs:
            self._capture(n, L, targets.shape[1])
        g, static, tgt = self.graphs[(n, L)]
        static["input_ids"].copy_(enc["input_ids"])
        if "token_type_ids" in enc:
            static["token_type_ids"].copy_(enc["token_type_ids"])
        else:
            static["token_type_ids"].zero_()
        static["attention_mask"].copy_(enc["attention_mask"][:, None, :].expand(n, L, L))
        tgt.copy_(targets.to(self.device))
        self.reset(seed)
        for st in self.gopt.state.values():
            for v in st.values():
                if torch.is_tensor(v):
                    v.zero_()
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()
        for s in range(steps):
            self.lr_t.fill_(lr * self._lr_factor(s, steps))
            g.replay()

    @torch.no_grad()
    def predict(self, batches):
        m = self.model
        m.eval()
        outs = []
        for batch in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs.append(m(**batch).logits.float())
        return torch.cat(outs)

    def make_batches(self, a, b=None, bs=256, max_length=512):
        lens = [len(x) for x in a] if b is None else [len(x) + len(y) for x, y in zip(a, b)]
        order = np.argsort(lens)
        batches = []
        for s in range(0, len(order), bs):
            o = order[s:s + bs]
            batches.append(self.encode([a[i] for i in o], [b[i] for i in o] if b is not None else None, max_length=max_length))
        return batches, order

# ----------------------------------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------------------------------

def _candidates(embs, probs, labels, quota, lens, max_len, rng, n_kmeans=6, n_herdsub=0):
    """Candidate D's: k-means medoids (different seeds), herding, and herding on random half-pools."""
    cands = []
    for s in range(n_kmeans):
        cands.append(("kmeans%d" % s, select("kmeans", embs, probs, labels, quota, s, lens=lens, max_tok=max_len)))
    cands.append(("herd", select("herd", embs, probs, labels, quota, 0, lens=lens, max_tok=max_len)))
    for s in range(n_herdsub):
        sub = np.where(np.random.RandomState(100 + s).rand(len(labels)) < 0.5)[0]
        ch = select("herd", embs[sub], probs[sub], labels[sub], quota, s, lens=lens[sub], max_tok=max_len)
        cands.append(("herdsub%d" % s, [int(sub[j]) for j in ch]))
    return cands


def _find_groups(texts_a, texts_b, labels, idx):
    """Groups of examples sharing text_a (or text_b) with >= 2 distinct labels (contrastive sets)."""
    from collections import defaultdict

    best, best_cov = [], 0
    for texts in ([texts_a, texts_b] if texts_b is not None else []):
        d = defaultdict(list)
        for i in idx:
            d[texts[i].strip().lower()].append(int(i))
        groups = [v for v in d.values() if 2 <= len(v) <= 12 and len(set(labels[v].tolist())) >= 2]
        cov = sum(len(v) for v in groups)
        if cov > best_cov:
            best, best_cov = groups, cov
    return best, best_cov / max(1, len(idx))


def _group_select(groups, embs, probs, plabels, quota, seed, lens, max_len):
    """Pick contrastive groups (k-means medoids over group embeddings); one teacher-correct member per label."""
    pred = probs.argmax(1)
    ok = (pred == plabels) & (lens <= max_len)
    G = []
    for v in groups:
        per = {}
        for j in v:
            if ok[j]:
                lab = int(plabels[j])
                if lab not in per or probs[j, lab] > probs[per[lab], lab]:
                    per[lab] = j
        if len(per) >= 2:
            G.append(sorted(per.values(), key=lambda j: plabels[j]))
    n = int(quota.sum())
    if len(G) < 3:
        return None
    s = np.mean([len(g) for g in G])
    k = int(min(len(G), max(1, round(n / s))))
    E = np.stack([(embs[g] / np.linalg.norm(embs[g], axis=1, keepdims=True)).mean(0) for g in G])
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    order = _kmeans_medoids(E, k, seed)
    rng = np.random.RandomState(seed)
    oset = set(order)
    rest = [i for i in rng.permutation(len(G)) if i not in oset]
    q = quota.copy()
    chosen = []
    for gi in list(order) + rest:
        if q.sum() < 2:
            break
        g = [j for j in G[gi] if q[plabels[j]] > 0]
        if len(g) < 2:
            continue
        for j in g:
            chosen.append(int(j))
            q[plabels[j]] -= 1
    if q.sum() > 0:
        mask = np.ones(len(plabels), bool)
        mask[chosen] = False
        sub = np.where(mask)[0]
        extra = select("kmeans", embs[sub], probs[sub], plabels[sub], q, seed, lens=lens[sub], max_tok=max_len)
        chosen += [int(sub[j]) for j in extra]
    return chosen


def _run_search(fs, cands, make_inputs, vb, yv, end_time, log):
    """Successive halving over candidate D's, scoring each by student accuracy on held-out real data."""
    accs = {nm: [] for nm, _ in cands}
    alive = [nm for nm, _ in cands]
    inputs = {}
    seed_base = 1000
    rnd = 0
    run_t = None
    while True:
        n_new = 1 if rnd < 2 else 2
        for nm in alive:
            for s in range(n_new):
                if time.time() + (run_t or 0) > end_time:
                    break
                if nm not in inputs:
                    inputs[nm] = make_inputs(dict(cands)[nm])
                t = time.time()
                fs.train(*inputs[nm], seed=seed_base + len(accs[nm]))
                accs[nm].append((fs.predict(vb).argmax(1) == yv).float().mean().item())
                dt = time.time() - t
                run_t = dt if run_t is None else 0.8 * run_t + 0.2 * dt
        done = time.time() + (run_t or 0) > end_time
        evald = [nm for nm in alive if accs[nm]]
        if not evald:
            ranked = []
            break
        mx = max(len(accs[nm]) for nm in evald)
        m = min(len(accs[nm]) for nm in evald)
        # compare on the common (paired) seeds when the round was cut short
        ranked = sorted(evald, key=lambda nm: -np.mean(accs[nm][:m]))
        log(f"round {rnd}: " + ", ".join(f"{nm}={np.mean(accs[nm]):.4f}/{len(accs[nm])}" for nm in ranked[:8]))
        if done or len(ranked) <= 1 or mx >= 40:
            break
        # halve, but keep a few finalists accumulating seeds until the budget is spent
        alive = ranked[: max(min(3, len(ranked)), math.ceil(len(ranked) / 2))]
        rnd += 1
    best = ranked[0] if ranked else cands[0][0]
    return best, accs



def _fit(tok, a, b, max_len):
    """Truncate texts (b first, then a) until the record fits in max_len tokens."""
    def n(a_, b_):
        return len(tok(a_, b_)["input_ids"]) if b_ is not None else len(tok(a_)["input_ids"])
    for _ in range(20):
        L = n(a, b)
        if L <= max_len:
            return a, b
        over = L - max_len + 2
        ia = tok(a, add_special_tokens=False)["input_ids"]
        if b is not None:
            ib = tok(b, add_special_tokens=False)["input_ids"]
            if len(ib) >= len(ia):
                b = tok.decode(ib[: max(1, len(ib) - over)])
            else:
                a = tok.decode(ia[: max(1, len(ia) - over)])
        else:
            a = tok.decode(ia[: max(1, len(ia) - over)])
    return a, b

def _distill_main(train, num_classes, n_distilled_samples, max_len, seed, state):
    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    pair = "text_b" in train.column_names
    N_total = len(train)
    _log(f"start: N={N_total} C={num_classes} n={n_distilled_samples} max_len={max_len} pair={pair}")

    MAX_N = 150_000
    if N_total > MAX_N:
        sub = np.sort(rng.choice(N_total, MAX_N, replace=False))
        train = train.select(sub)
    texts_a = list(train["text_a"])
    texts_b = list(train["text_b"]) if pair else None
    labels = np.asarray(train["label"], dtype=np.int64)
    N = len(labels)
    freq = np.bincount(labels, minlength=num_classes).astype(np.float64)
    _log("loaded columns")

    perm = rng.permutation(N)
    n_val = int(min(1000, max(min(100, N // 3), N // 8)))
    val_idx = perm[:n_val]
    rest = perm[n_val:]

    # Teacher (trained on everything except the validation split)
    teacher_deadline = time.time() + max(60.0, min(240.0, TIME_LIMIT * 0.5 - _elapsed() - 120))
    model, tok = train_teacher([texts_a[i] for i in rest], None if texts_b is None else [texts_b[i] for i in rest],
                               labels[rest], num_classes, teacher_deadline, device, rng)

    POOL = 40_000
    groups, cov = ([], 0.0)
    if pair:
        groups, cov = _find_groups(texts_a, texts_b, labels, rest)
        _log(f"contrastive groups: {len(groups)} (coverage {cov:.2f})")
    use_groups = len(groups) >= 30 and cov >= 0.05
    if use_groups:
        gperm = rng.permutation(len(groups))
        members, tot = [], 0
        for gi in gperm:
            if tot >= POOL // 2:
                break
            members += groups[gi]
            tot += len(groups[gi])
        others = np.setdiff1d(rest, np.asarray(members))
        others = others[rng.permutation(len(others))]  # setdiff1d sorts; keep the fill-up random
        pool = np.sort(np.concatenate([np.asarray(members), others[: max(0, POOL - len(members))]]))
    else:
        pool = np.sort(rest[: min(len(rest), POOL)])
    logits, embs, _ = teacher_infer(model, tok, texts_a, texts_b, pool, device)
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    _log("pool inferred")
    del model
    torch.cuda.empty_cache()

    btok = AutoTokenizer.from_pretrained(MODEL)
    full = _encode(btok, [texts_a[i] for i in pool], None if texts_b is None else [texts_b[i] for i in pool], 1000)
    lens = np.array([len(x) for x in full["input_ids"]])
    plabels = labels[pool]

    quota = allocate(freq, n_distilled_samples)
    _log(f"quota {quota.tolist()}")
    cands = _candidates(embs, probs, plabels, quota, lens, max_len, rng, n_kmeans=1)
    state["fallback"] = lambda: _records(cands[0][1], pool, texts_a, texts_b, labels, btok, max_len)

    # Student-in-the-loop evaluation
    fs = FastStudent(num_classes, device)
    vb, vorder = fs.make_batches([texts_a[i] for i in val_idx], None if texts_b is None else [texts_b[i] for i in val_idx])
    yv = torch.tensor(labels[val_idx][vorder], device=device)

    def soft_targets(ch, T):
        z = logits[ch] / T
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p = np.round(p, 4)
        p[np.arange(len(ch)), p.argmax(1)] += 1 - p.sum(1)
        return p

    def make_inputs(ch, T=None):
        a = [texts_a[int(pool[j])] for j in ch]
        b = None if texts_b is None else [texts_b[int(pool[j])] for j in ch]
        if T is None:
            tg = torch.eye(num_classes)[plabels[ch]]
        else:
            tg = torch.tensor(soft_targets(ch, T).astype(np.float16).astype(np.float32))
        return fs.encode(a, b), tg

    # time one run to size the candidate set
    t = time.time()
    fs.train(*make_inputs(cands[0][1]), seed=0)
    fs.predict(vb)
    run_t = time.time() - t
    # leave a margin that scales with the cost of one run (a run may take longer than the estimate)
    end_time = time.time() + min(TIME_LIMIT - 120, TIME_LIMIT - 45 - 1.5 * run_t) - _elapsed()
    budget_runs = (end_time - time.time()) / run_t
    if budget_runs < 2:
        _log(f"no time for search (run {run_t:.1f}s)")
        return _records(cands[0][1], pool, texts_a, texts_b, labels, btok, max_len)[:n_distilled_samples]
    n_cands = int(np.clip(budget_runs / 3.2, 4, 40))
    _log(f"run time {run_t:.1f}s, budget {budget_runs:.0f} runs -> {n_cands} candidates")
    if use_groups:
        pos = {int(p): j for j, p in enumerate(pool)}
        groups_p = [[pos[i] for i in g if i in pos] for g in groups]
        groups_p = [g for g in groups_p if len(g) >= 2]
        n_g = int(round(n_cands * 2 / 3))
        gc = []
        for s in range(n_g):
            ch = _group_select(groups_p, embs, probs, plabels, quota, s, lens, max_len)
            if ch is not None:
                gc.append(("group%d" % s, ch))
        rem = max(2, n_cands - len(gc))
        cands = gc + _candidates(embs, probs, plabels, quota, lens, max_len, rng, n_kmeans=max(1, rem // 2),
                                 n_herdsub=max(1, rem - rem // 2))
    else:
        nk = int(math.ceil(n_cands / 2))
        cands = _candidates(embs, probs, plabels, quota, lens, max_len, rng, n_kmeans=nk, n_herdsub=n_cands - nk)
    # rename/unique
    seen, uc = set(), []
    for nm, ch in cands:
        key = tuple(sorted(ch))
        if key not in seen:
            seen.add(key)
            uc.append((nm, ch))
    cands = uc
    _log(f"{len(cands)} unique candidates")
    n_check = 8 if budget_runs >= 40 else 0
    best, accs = _run_search(fs, cands, make_inputs, vb, yv, end_time - n_check * run_t, _log)
    chosen = dict(cands)[best]
    _log(f"best {best} {np.mean(accs[best]):.4f} over {len(accs[best])} seeds")
    state["fallback"] = lambda: _records(chosen, pool, texts_a, texts_b, labels, btok, max_len)

    # Paired check: teacher soft labels (T=2) vs hard labels on the same student seeds.
    soft = None
    if n_check:
        inp = make_inputs(chosen, T=2.0)
        sa = []
        for k in range(min(n_check, len(accs[best]))):
            if time.time() + run_t > end_time:
                break
            fs.train(*inp, seed=1000 + k)
            sa.append((fs.predict(vb).argmax(1) == yv).float().mean().item())
        if sa:
            hard_m = float(np.mean(accs[best][: len(sa)]))
            _log(f"soft-label check: soft {np.mean(sa):.4f} vs hard {hard_m:.4f} over {len(sa)} seeds")
            if len(sa) >= 4 and np.mean(sa) > hard_m + 0.005:
                soft = soft_targets(chosen, 2.0)

    out = _records(chosen, pool, texts_a, texts_b, labels, btok, max_len)
    if soft is not None:
        for r, p in zip(out, soft):
            r["label"] = [float(x) for x in p]
    _log(f"done: {len(out)} records")
    return out[:n_distilled_samples]

def _records(chosen, pool, texts_a, texts_b, labels, btok, max_len):
    out = []
    for j in chosen:
        i = int(pool[j])
        a, b = texts_a[i], (texts_b[i] if texts_b is not None else None)
        if not a.strip():
            a = "."
        if b is not None and not b.strip():
            b = "."
        a, b = _fit(btok, a, b, max_len)
        r = {"text_a": a, "label": int(labels[i])}
        if b is not None:
            r["text_b"] = b
        out.append(r)
    return out


def _random_fallback(train, num_classes, n, max_len, seed):
    from transformers import AutoTokenizer

    rng = np.random.RandomState(seed)
    btok = AutoTokenizer.from_pretrained(MODEL)
    pair = "text_b" in train.column_names
    labels = np.asarray(train["label"], dtype=np.int64)
    quota = allocate(np.bincount(labels, minlength=num_classes).astype(float), n)
    chosen = []
    for c in range(num_classes):
        m = np.where(labels == c)[0]
        if len(m):
            chosen += list(rng.choice(m, min(len(m), quota[c]), replace=False))
    sub = train.select([int(i) for i in chosen])
    ta = list(sub["text_a"])
    tb = list(sub["text_b"]) if pair else None
    return _records(list(range(len(chosen))), np.arange(len(chosen)), ta, tb, labels[chosen], btok, max_len)


def distill(train, num_classes: int, n_distilled_samples: int, max_len: int, seed: int) -> list[dict]:
    """Return D': at most `n_distilled_samples` records, each at most `max_len` bert-base-uncased tokens."""
    import traceback

    state = {}
    try:
        out = _distill_main(train, num_classes, n_distilled_samples, max_len, seed, state)
        if out:
            return out
    except Exception as e:
        _log(f"main pipeline failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
    if "fallback" in state:
        try:
            _log("using fallback selection")
            return state["fallback"]()[:n_distilled_samples]
        except Exception as e:
            _log(f"fallback failed: {e}")
    _log("using random fallback")
    return _random_fallback(train, num_classes, n_distilled_samples, max_len, seed)[:n_distilled_samples]
