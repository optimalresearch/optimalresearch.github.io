"""Teacher-guided, student-validated dataset distillation for BERT text classification.

Pipeline (all inside the 15-minute budget, wall-clock bounded by an internal deadline):
  1. Stratified pool from the training split; hold out a validation split.
  2. Fine-tune a bert-base-uncased teacher on the pool (time-budgeted).
  3. Build many candidate distilled sets from teacher-confident real examples (several candidate
     "types": hard vs teacher-soft labels, class-allocation by prior power, contrastive groups for
     pair tasks whose first text repeats across labels).
  4. Score candidates by simulating the exact student recipe (200 full-batch AdamW steps) and
     measuring accuracy on the held-out validation split; successive halving over student seeds.
  5. Return the best candidate.
"""
from __future__ import annotations

import collections
import math
import os
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_scheduler

MODEL = "bert-base-uncased"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _env(name, default):
    v = os.environ.get(name)
    return type(default)(v) if v is not None else default


def _log(*a):
    if os.environ.get("DISTILL_VERBOSE"):
        print(f"[distill {time.strftime('%H:%M:%S')}]", *a, flush=True)


def _to_dev(ids, tts, idx):
    L = max(len(ids[i]) for i in idx)
    L = (L + 7) // 8 * 8
    inp = np.zeros((len(idx), L), dtype=np.int64)
    tt = np.zeros((len(idx), L), dtype=np.int64)
    am = np.zeros((len(idx), L), dtype=np.int64)
    for j, i in enumerate(idx):
        n = len(ids[i])
        inp[j, :n] = ids[i]
        am[j, :n] = 1
        if tts is not None:
            tt[j, :n] = tts[i]
    return torch.from_numpy(inp).to(DEV), torch.from_numpy(tt).to(DEV), torch.from_numpy(am).to(DEV)


def _len_batches(ids, bs, rng=None, max_tokens=None):
    order = np.argsort([len(x) for x in ids], kind="stable")
    chunks = []
    i = 0
    while i < len(order):
        b = bs
        if max_tokens is not None:
            L = len(ids[order[min(i + bs, len(order)) - 1]])
            b = max(1, min(bs, max_tokens // max(L, 1)))
        chunks.append(order[i:i + b])
        i += b
    if rng is not None:
        rng.shuffle(chunks)
    return chunks


def _param_groups(model, wd):
    no_decay = ["bias", "LayerNorm.weight"]
    return [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": wd},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]


# --------------------------------------------------------------------------------------------------------------
# teacher
# --------------------------------------------------------------------------------------------------------------
def _train_teacher(ids, tts, labels, K, time_budget, seed, lr=5e-5, bs=32, max_epochs=3, min_examples=60000):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=K).to(DEV)
    opt = torch.optim.AdamW(_param_groups(model, 0.01), lr=lr)
    n = len(ids)
    epochs = int(min(max_epochs, max(1, math.ceil(min_examples / max(n, 1)))))
    total = math.ceil(n / bs) * epochs
    y = torch.tensor(labels, dtype=torch.long)
    warm = max(1, int(0.06 * total))
    sch = None
    model.train()
    t0 = time.time()
    step = 0
    PROBE = 25
    while step < total:
        for idx in _len_batches(ids, bs, rng):
            if step == PROBE:
                torch.cuda.synchronize()
                rate = (time.time() - t0) / PROBE
                feasible = int(time_budget / max(rate, 1e-6))
                total = max(min(total, feasible), PROBE + 10)
                warm = max(1, int(0.06 * total))
                sch = get_scheduler("linear", opt, num_warmup_steps=warm, num_training_steps=total)
                for _ in range(PROBE):
                    sch.step()
            if sch is None:
                for g in opt.param_groups:
                    g["lr"] = lr * min(1.0, (step + 1) / warm)
            inp, tt, am = _to_dev(ids, tts, idx)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_ids=inp, token_type_ids=tt, attention_mask=am).logits
            loss = F.cross_entropy(logits.float(), y[idx].to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sch is not None:
                sch.step()
            step += 1
            if step >= total:
                break
    _log(f"teacher: {step} steps in {time.time() - t0:.0f}s (n={n}, epochs<={epochs})")
    model.eval()
    return model


@torch.inference_mode()
def _infer(model, ids, tts, bs=256):
    K = model.config.num_labels
    logits = np.zeros((len(ids), K), dtype=np.float32)
    for idx in _len_batches(ids, bs, max_tokens=bs * 128):
        inp, tt, am = _to_dev(ids, tts, idx)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, token_type_ids=tt, attention_mask=am)
        logits[idx] = out.logits.float().cpu().numpy()
    return logits


# --------------------------------------------------------------------------------------------------------------
# student simulation (replica of the scoring recipe)
# --------------------------------------------------------------------------------------------------------------
class _StudentSim:
    def __init__(self, K):
        self.K = K
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=K).to(DEV)
        self.init = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def train(self, ids, tts, targets, seed, steps=200, lr=1e-4):
        torch.manual_seed(seed)
        m = self.model
        m.load_state_dict(self.init)
        m.classifier.weight.data.normal_(0.0, m.config.initializer_range)
        m.classifier.bias.data.zero_()
        opt = torch.optim.AdamW(_param_groups(m, 0.01), lr=lr)
        sch = get_scheduler("cosine", opt, num_warmup_steps=steps * 0.5, num_training_steps=steps)
        n = len(ids)
        bs = min(64, n)
        tgt = torch.as_tensor(np.asarray(targets, dtype=np.float32)).to(DEV)
        g = np.random.RandomState(seed)
        full = _to_dev(ids, tts, list(range(n))) if bs == n else None
        perm = []
        m.train()
        for _ in range(steps):
            if full is not None:
                (inp, tt, am), sel = full, torch.arange(n, device=DEV)
            else:
                if len(perm) < bs:
                    perm = g.permutation(n).tolist()
                s, perm = perm[:bs], perm[bs:]
                inp, tt, am = _to_dev(ids, tts, s)
                sel = torch.tensor(s, device=DEV)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = m(input_ids=inp, token_type_ids=tt, attention_mask=am).logits
            loss = F.cross_entropy(logits.float(), tgt[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sch.step()

    @torch.inference_mode()
    def predict(self, ids, tts, bs=512):
        m = self.model
        m.eval()
        out = np.zeros((len(ids), self.K), dtype=np.float32)
        for idx in _len_batches(ids, bs, max_tokens=bs * 96):
            inp, tt, am = _to_dev(ids, tts, idx)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out[idx] = m(input_ids=inp, token_type_ids=tt, attention_mask=am).logits.float().cpu().numpy()
        return out


def _quotas(n, prior, power, avail):
    K = len(prior)
    p = np.asarray(prior, dtype=np.float64) ** power
    p = p * (np.asarray(avail) > 0)
    p = p / p.sum()
    q = np.floor(p * n).astype(int)
    q = np.where((np.asarray(avail) > 0) & (q == 0), 1, q)
    while q.sum() > n:
        q[np.argmax(q)] -= 1
    q = np.minimum(q, avail)
    for _ in range(n * K):
        if q.sum() >= n:
            break
        room = np.asarray(avail) - q
        if room.max() <= 0:
            break
        deficit = np.where(room > 0, p * n - q, -np.inf)
        q[int(np.argmax(deficit))] += 1
    return q.tolist()


# --------------------------------------------------------------------------------------------------------------
def _distill_main(train, num_classes: int, n_distilled_samples: int, max_len: int, seed: int, t_start: float) -> list[dict]:
    deadline = t_start + _env("DISTILL_BUDGET", 720.0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    K = num_classes
    pair = "text_b" in train.column_names
    tok = AutoTokenizer.from_pretrained(MODEL)

    labels_all = np.asarray(train["label"], dtype=np.int64)
    N = len(labels_all)
    POOL_MAX = _env("DISTILL_POOL_MAX", 60000)
    if N > POOL_MAX:
        pool = []
        for c in range(K):
            idx = np.where(labels_all == c)[0]
            m = max(min(len(idx), 200), int(round(POOL_MAX * len(idx) / N)))
            pool.append(rng.choice(idx, min(m, len(idx)), replace=False))
        pool = np.sort(np.concatenate(pool))
    else:
        pool = np.arange(N)
    sub = train.select(pool.tolist())
    ta = ["" if x is None else str(x) for x in sub["text_a"]]
    tb = ["" if x is None else str(x) for x in sub["text_b"]] if pair else None
    y = labels_all[pool]
    P = len(y)
    _log(f"pool {P} of {N}, t={time.time() - t_start:.0f}s")

    TL = int(min(_env("DISTILL_TEACHER_LEN", 256), max_len))
    if pair:
        enc = tok(ta, tb, truncation="longest_first", max_length=TL)
    else:
        enc = tok(ta, truncation=True, max_length=TL)
    ids = enc["input_ids"]
    tts = enc["token_type_ids"] if pair else None
    tlen = np.array([len(x) for x in ids])
    ok_text = np.array([bool(a.strip()) and (not pair or bool(b.strip())) for a, b in zip(ta, tb if pair else ta)])
    _log(f"tokenized t={time.time() - t_start:.0f}s")

    # validation split (held out from candidates and teacher)
    n_val = int(min(_env("DISTILL_NVAL", 2000), max(100, P // 5)))
    perm = rng.permutation(P)
    val = np.sort(perm[:n_val])
    is_val = np.zeros(P, dtype=bool)
    is_val[val] = True
    rest = np.where(~is_val)[0]

    teacher_budget = min(_env("DISTILL_TEACHER_SEC", 200.0), max(20.0, (deadline - time.time()) * 0.35))
    model = _train_teacher([ids[i] for i in rest], [tts[i] for i in rest] if pair else None,
                           y[rest].tolist(), K, teacher_budget, seed)
    INF_MAX = _env("DISTILL_INF_MAX", 40000)
    cand_all = rest if len(rest) <= INF_MAX else np.sort(rng.choice(rest, INF_MAX, replace=False))
    logits_c = _infer(model, [ids[i] for i in cand_all], [tts[i] for i in cand_all] if pair else None)
    del model
    torch.cuda.empty_cache()
    probs = np.full((P, K), np.nan, dtype=np.float32)
    probs[cand_all] = torch.softmax(torch.from_numpy(logits_c), -1).numpy()
    _log(f"teacher done t={time.time() - t_start:.0f}s, cand acc {(probs[cand_all].argmax(1) == y[cand_all]).mean():.3f}")

    flen_cache = {}

    def fits(i):
        if tlen[i] < TL:
            return True
        if i not in flen_cache:
            flen_cache[i] = len(tok(ta[i], tb[i])["input_ids"]) if pair else len(tok(ta[i])["input_ids"])
        return flen_cache[i] <= max_len

    prior = np.bincount(y, minlength=K) / P
    conf_thr = _env("DISTILL_CONF", 0.9)
    pools = []
    for c in range(K):
        m = (y[cand_all] == c) & ok_text[cand_all]
        pc = probs[cand_all, c]
        good = cand_all[m & (pc >= conf_thr)]
        if len(good) < 4 * n_distilled_samples:
            allc = cand_all[m]
            good = allc[np.argsort(-probs[allc, c])[: 4 * n_distilled_samples]]
        pools.append(good)
    avail = np.array([len(p) for p in pools])

    # contrastive groups (pair tasks where the same text_a appears with several labels)
    cgroups = []
    fullgroups = []  # groups whose first text appears with every class (for contrastive packing)
    if pair:
        gmap = collections.defaultdict(list)
        for i in rest:
            if ok_text[i] and tlen[i] < TL:
                gmap[ta[i]].append(int(i))
        for g in gmap.values():
            labs = set(y[g].tolist())
            if len(labs) >= 2:
                if len(labs) == K:
                    fullgroups.append(g)
                gg = [i for i in g if probs[i, y[i]] >= conf_thr]
                if len(set(y[gg].tolist())) >= 2:
                    cgroups.append(gg)
    use_contrast = len(cgroups) >= n_distilled_samples
    use_cpack = len(fullgroups) >= 2 * n_distilled_samples
    _log(f"pools {avail.tolist()} contrast groups {len(cgroups)} full groups {len(fullgroups)}")

    def seg_len(i):
        # tokens contributed by example i inside a pack (without [CLS]/[SEP]s); exact when not truncated
        return int(tlen[i]) - (3 if pair else 2)

    def build(members, soft):
        members = list(members)
        a = " ".join(ta[i] for i in members)
        b = " ".join(tb[i] for i in members) if pair else None
        c = int(y[members[0]])
        if soft:
            tgt = np.asarray(probs[members].mean(0), dtype=np.float64)
            if not np.all(np.isfinite(tgt)):
                tgt = np.eye(K)[c]
            elif int(np.argmax(tgt)) != c:  # keep the record's label faithful when the teacher disagrees
                tgt = 0.5 * np.eye(K)[c] + 0.5 * tgt
        else:
            tgt = np.eye(K)[c]
        return [a, b, np.asarray(tgt, dtype=np.float64), members]

    def make_candidate(cseed, kind, power, soft, m):
        r = np.random.RandomState(cseed)
        recs = []
        if kind == "contrast":
            for gi in r.permutation(len(cgroups)):
                g = cgroups[gi]
                labs = sorted(set(y[g].tolist()))
                picks = [int(r.choice([i for i in g if y[i] == c])) for c in labs]
                picks = [i for i in picks if fits(i)]
                if len(picks) < 2 or len(recs) + len(picks) > n_distilled_samples:
                    continue
                recs += [build([i], soft) for i in picks]
                if len(recs) >= n_distilled_samples - 1:
                    break
            return recs
        if kind == "cpack":
            budget = max_len - 3
            target_members = m if m > 0 else 10 ** 6
            order = r.permutation(len(fullgroups))
            pos = 0
            while len(recs) + K <= n_distilled_samples and pos < len(order):
                sets, used = [], 0
                while pos < len(order) and len(sets) < target_members:
                    g = fullgroups[order[pos]]
                    picks = [int(r.choice([i for i in g if y[i] == c])) for c in range(K)]
                    if any(probs[i, y[i]] != probs[i, y[i]] for i in picks):  # missing teacher probs
                        pos += 1
                        continue
                    L = max(seg_len(i) for i in picks)
                    if used + L > budget:
                        if not sets:
                            pos += 1
                            continue
                        break
                    sets.append(picks)
                    used += L
                    pos += 1
                if not sets:
                    break
                for c in range(K):
                    mem = [p[c] for p in sets]
                    rec = build(mem, soft)
                    if not soft:
                        rec[2] = np.eye(K)[c]
                    recs.append(rec)
            return recs
        q = _quotas(n_distilled_samples, prior, power, avail)
        budget = max_len - (3 if pair else 2)
        for c in range(K):
            if q[c] == 0:
                continue
            order = r.permutation(pools[c])
            if m == 1:
                got = 0
                for i in order:
                    if fits(i):
                        recs.append(build([i], soft))
                        got += 1
                        if got == q[c]:
                            break
                continue
            # packing: each record gets up to m members (m=0: as many as fit), within the token budget
            short = [int(i) for i in order if tlen[i] < TL]
            target_members = m if m > 0 else 10 ** 6
            per_rec = budget
            pos = 0
            made = 0
            used_set = set()
            for _ in range(q[c]):
                mem, used = [], 0
                while pos < len(short) and len(mem) < target_members:
                    i = short[pos]
                    L = seg_len(i)
                    if used + L > per_rec:
                        if not mem:
                            pos += 1
                            continue
                        break
                    mem.append(i)
                    used += L
                    pos += 1
                if mem:
                    recs.append(build(mem, soft))
                    used_set.update(mem)
                    made += 1
            if made < q[c]:  # not enough short examples: fill with single (possibly long) examples that fit
                for i in order:
                    if made >= q[c]:
                        break
                    if int(i) not in used_set and fits(i):
                        recs.append(build([int(i)], soft))
                        made += 1
        return recs

    def verify(recs):
        # exact token-length check; drop trailing members until the record fits
        out = []
        for a, b, tgt, mem in recs:
            while True:
                n = len(tok(a, b)["input_ids"]) if pair else len(tok(a)["input_ids"])
                if n <= max_len or len(mem) <= 1:
                    break
                mem = mem[:-1]
                a = " ".join(ta[i] for i in mem)
                b = " ".join(tb[i] for i in mem) if pair else None
                if tgt.max() < 1.0 - 1e-9:
                    tgt = build(mem, True)[2]
            if n <= max_len:
                out.append([a, b, tgt, mem])
        return out

    imbalanced = prior.max() / max(prior.min(), 1e-9) > 1.3
    powers = [0.5, 1.0, 0.0] if imbalanced else [0.0]
    packs = [int(x) for x in os.environ.get("DISTILL_PACKS", "4,8,0").split(",")]
    kinds = []
    if use_cpack:
        kinds += [("cpack", 0.0, False, 4), ("random", powers[0], True, 4), ("cpack", 0.0, True, 4),
                  ("random", powers[0], True, 0), ("cpack", 0.0, False, 0)]
    else:
        for m in packs:
            for pw in powers:
                kinds.append(("random", pw, True, m))
    n_cand = max(_env("DISTILL_NCAND", 40), len(kinds))
    cands = []
    for k in range(n_cand):
        kind, pw, soft, m = kinds[k % len(kinds)]
        recs = make_candidate(seed * 7919 + k, kind, pw, soft, m)
        if m != 1:
            recs = verify(recs)
        if not recs:
            continue
        cands.append({"k": k, "kind": kind, "power": pw, "soft": soft, "pack": m, "recs": recs, "scores": []})
    _log(f"{len(cands)} candidates built t={time.time() - t_start:.0f}s")

    vids = [ids[i] for i in val]
    vtts = [tts[i] for i in val] if pair else None
    vy = y[val]
    sim = _StudentSim(K)
    sim_times = []

    def evaluate(cd, sseed):
        t = time.time()
        if "enc" not in cd:
            A = [r[0] for r in cd["recs"]]
            if pair:
                e = tok(A, [r[1] for r in cd["recs"]])
                cd["enc"] = (e["input_ids"], e["token_type_ids"])
            else:
                cd["enc"] = (tok(A)["input_ids"], None)
            cd["tgt"] = np.array([r[2] / r[2].sum() for r in cd["recs"]], dtype=np.float32)
        sim.train(cd["enc"][0], cd["enc"][1], cd["tgt"], sseed)
        acc = float((sim.predict(vids, vtts).argmax(1) == vy).mean())
        cd["scores"].append(acc)
        sim_times.append(time.time() - t)
        return acc

    fails = [0]

    def safe_eval(cd, sseed):
        try:
            return evaluate(cd, sseed)
        except Exception as e:
            _log(f"sim failed: {type(e).__name__}: {e}")
            fails[0] += 1
            cd["scores"].append(-1.0)
            torch.cuda.empty_cache()
            return -1.0

    # adapt the number of candidates to the time left (successive halving costs ~2.3 sims per candidate)
    safe_eval(cands[0], 1000 + 17 * seed)
    per_sim = sim_times[-1] if sim_times else 60.0
    afford = (deadline - time.time()) / max(per_sim, 1e-3)
    n_use = int(max(min(len(kinds), len(cands)), min(len(cands), afford / 2.4)))
    _log(f"sim {per_sim:.1f}s, affordable {afford:.0f} sims -> {n_use} candidates")
    alive = list(range(n_use))
    rnd = 0
    out_of_time = False
    while not out_of_time:
        for ci in alive:
            if len(cands[ci]["scores"]) > rnd:
                continue
            est = np.max(sim_times[-5:]) if sim_times else 15.0
            if time.time() + est > deadline or fails[0] >= 3:
                out_of_time = True
                break
            safe_eval(cands[ci], 1000 + 17 * seed + rnd)
        if out_of_time:
            break
        _log(f"round {rnd}: " + " ".join(f"{cands[ci]['kind'][0]}{cands[ci]['pack']}p{cands[ci]['power']}{'s' if cands[ci]['soft'] else 'h'}:{np.mean(cands[ci]['scores']):.3f}" for ci in alive) + f" t={time.time() - t_start:.0f}s")
        if len(alive) <= 2 and rnd >= 5:
            break
        keep = max(2, int(math.ceil(len(alive) / 2))) if len(alive) > 2 else len(alive)
        alive = sorted(alive, key=lambda ci: -np.mean(cands[ci]["scores"]))[:keep]
        rnd += 1
    scored = [cd for cd in cands if cd["scores"]]
    if scored:
        maxn = max(len(cd["scores"]) for cd in scored)
        top = [cd for cd in scored if len(cd["scores"]) >= max(1, maxn - 1)]
        best = max(top, key=lambda cd: np.mean(cd["scores"]))
    else:
        best = cands[0]
    _log(f"best: {best['kind']} pack={best['pack']} power={best['power']} soft={best['soft']} scores={[round(s, 3) for s in best['scores']]}")

    out = []
    for a, b, t, _ in best["recs"]:
        r = {"text_a": a}
        if pair:
            r["text_b"] = b
        if best["soft"]:
            p = np.asarray(t, dtype=np.float64)
            p = p / p.sum()
            r["label"] = [float(x) for x in p]
        else:
            r["label"] = int(np.argmax(t))
        out.append(r)
    _log(f"done t={time.time() - t_start:.0f}s")
    return out


def _fallback(train, num_classes, n_distilled_samples, max_len, seed):
    """Simple, fast, always-valid output: random real examples per class, truncated to fit max_len."""
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    pair = "text_b" in train.column_names
    labels = np.asarray(train["label"], dtype=np.int64)
    K = num_classes
    out = []
    for c in range(K):
        quota = n_distilled_samples // K + (1 if c < n_distilled_samples % K else 0)
        idx = np.where(labels == c)[0].tolist()
        rng.shuffle(idx)
        got = 0
        for i in idx[: 50 * max(quota, 1)]:
            if got >= quota:
                break
            ex = train[int(i)]
            a = "" if ex["text_a"] is None else str(ex["text_a"])
            b = ("" if ex["text_b"] is None else str(ex["text_b"])) if pair else None
            if not a.strip() or (pair and not b.strip()):
                continue
            n = len(tok(a, b)["input_ids"]) if pair else len(tok(a)["input_ids"])
            if n > max_len:
                if pair:
                    e = tok(a, b, truncation="longest_first", max_length=max_len)
                    ids, tt = e["input_ids"], e["token_type_ids"]
                    a = tok.decode([t for t, s in zip(ids, tt) if s == 0][1:-1])
                    b = tok.decode([t for t, s in zip(ids, tt) if s == 1][:-1])
                    if not a.strip() or not b.strip():
                        continue
                    n = len(tok(a, b)["input_ids"])
                else:
                    e = tok(a, truncation=True, max_length=max_len)
                    a = tok.decode(e["input_ids"][1:-1])
                    n = len(tok(a)["input_ids"])
                if n > max_len or not a.strip():
                    continue
            r = {"text_a": a, "label": int(c)}
            if pair:
                r["text_b"] = b
            out.append(r)
            got += 1
    return out[:n_distilled_samples]


def distill(train, num_classes: int, n_distilled_samples: int, max_len: int, seed: int) -> list[dict]:
    t_start = time.time()
    try:
        out = _distill_main(train, num_classes, n_distilled_samples, max_len, seed, t_start)
        if out:
            return out[:n_distilled_samples]
    except Exception as e:  # never fail: fall back to a simple valid distilled set
        _log(f"main pipeline failed: {type(e).__name__}: {e}")
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    return _fallback(train, num_classes, n_distilled_samples, max_len, seed)
