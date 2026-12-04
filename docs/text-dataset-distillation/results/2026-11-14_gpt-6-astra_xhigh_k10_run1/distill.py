"""Learn task features, then select a small teaching set by internal validation."""
from __future__ import annotations
import math
import os
import time
import random
import numpy as np
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def _records(indices, train):
    result = []
    for i in indices:
        row = dict(train[int(i)])
        for key in ('text_a','text_b'):
            if key in row:
                row[key] = str(row[key]).strip()[:20000] or '.'
        row['label'] = int(row['label'])
        result.append(row)
    return result


def _tokenize(records, tokenizer, pair, max_len):
    encoded = tokenizer([r['text_a'].lstrip()[:max(4000,max_len*20)] for r in records],
                        [r['text_b'].lstrip()[:max(4000,max_len*20)] for r in records] if pair else None,
                        truncation=True, max_length=max_len)
    return [{k: encoded[k][i] for k in encoded} for i in range(len(records))]


def _batch(items, tokenizer, device):
    return tokenizer.pad(items, padding=True, pad_to_multiple_of=8, return_tensors='pt').to(device)


def _quotas(y, num_classes, budget, power=0.):
    counts = np.bincount(y, minlength=num_classes).astype(float)
    weights = np.where(counts > 0, np.maximum(counts, 1) ** power, 0.)
    raw = weights / max(weights.sum(), 1) * budget
    quotas = np.floor(raw).astype(int)
    for c in np.argsort(-(raw - quotas))[:budget - quotas.sum()]:
        quotas[c] += 1
    quotas=np.minimum(quotas,counts.astype(int))
    while quotas.sum()<min(budget,int(counts.sum())):
        eligible=np.flatnonzero(counts>quotas)
        if not len(eligible): break
        c=int(eligible[np.argmax(weights[eligible]/(quotas[eligible]+1))])
        quotas[c]+=1
    return quotas


def _select(features, probs, y, quotas, seed, quantile=.3, mode='cluster', jitter=0):
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed)
    chosen = []
    for c, quota in enumerate(quotas):
        ix = np.flatnonzero(y == c)
        if quota <= 0 or len(ix) == 0:
            continue
        if len(ix)<=quota:
            chosen.extend(ix.tolist())
            continue
        if isinstance(quantile, (tuple, list)):
            lo, hi = np.quantile(probs[ix, c], quantile)
            selected = ix[(probs[ix, c] >= lo) & (probs[ix, c] <= hi) & (probs[ix].argmax(-1) == c)]
            if len(selected) >= quota:
                ix = selected
            else:
                ix = ix[probs[ix, c] >= np.quantile(probs[ix, c], .3)]
        else:
            ix = ix[probs[ix, c] >= np.quantile(probs[ix, c], quantile)]
        quota = min(int(quota), len(ix))
        f = features[ix]
        if mode == 'random':
            chosen.extend(rng.choice(ix, quota, replace=False).tolist())
        elif mode == 'herd':
            mean = f.mean(0)
            total = np.zeros_like(mean)
            available = np.ones(len(ix), dtype=bool)
            for j in range(quota):
                dist = np.sum((f - (j + 1) * mean + total) ** 2, axis=1)
                dist[~available] = np.inf
                pos = int(np.argmin(dist))
                available[pos] = False
                chosen.append(int(ix[pos]))
                total += f[pos]
        else:
            km = KMeans(n_clusters=quota, random_state=seed, n_init=5).fit(f)
            for j in range(quota):
                members = np.flatnonzero(km.labels_ == j)
                if not len(members):
                    continue
                dist = np.sum((f[members] - km.cluster_centers_[j]) ** 2, axis=1)
                ranked = members[np.argsort(dist)]
                pos = int(rng.choice(ranked[:min(jitter + 1, len(ranked))]))
                chosen.append(int(ix[pos]))
    return chosen


def _train_teacher(model, items, y, tokenizer, device, rng, started):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=.01)
    steps = min(400, max(180, len(items) // 24))
    model.train()
    order = rng.permutation(len(items))
    cursor = 0
    for step in range(steps):
        if time.monotonic() - started > 200:
            break
        if cursor + 32 > len(order):
            order = rng.permutation(len(items))
            cursor = 0
        ix = order[cursor:cursor + 32]
        cursor += len(ix)
        batch = _batch([items[int(i)] for i in ix], tokenizer, device)
        target = torch.tensor(y[ix], device=device)
        lr = 3e-5 * min(1., (step + 1) / 30) * (1. - .8 * step / steps)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            loss = model(**batch, labels=target).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    model.eval()
    features, probabilities = [], []
    with torch.inference_mode():
        for start in range(0, len(items), 96):
            batch = _batch(items[start:start + 96], tokenizer, device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                output = model.bert(**batch)
                feature = output.last_hidden_state[:, 0]
                logits = model.classifier(output.pooler_output)
            features.append(feature.float().cpu().numpy())
            probabilities.append(logits.float().softmax(-1).cpu().numpy())
    features = np.concatenate(features)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    return features, np.concatenate(probabilities)


def _fit_and_score(model, initial, items, targets, validation, val_y, tokenizer, device, seed, steps=200, deadline=float("inf")):
    torch.manual_seed(seed)
    random.seed(seed)
    model.load_state_dict(initial)
    if seed == 0:
        weight = torch.empty(model.classifier.weight.shape, device='cpu').normal_(mean=0., std=model.config.initializer_range)
        model.classifier.weight.data.copy_(weight)
    else:
        model.classifier.weight.data.normal_(mean=0., std=model.config.initializer_range)
    model.classifier.bias.data.zero_()
    model.train()
    groups = [
        {'params': [p for n, p in model.named_parameters() if not ('bias' in n or 'LayerNorm.weight' in n)], 'weight_decay': .01},
        {'params': [p for n, p in model.named_parameters() if 'bias' in n or 'LayerNorm.weight' in n], 'weight_decay': 0.},
    ]
    optimizer = torch.optim.AdamW(groups, lr=1e-4)
    batch = _batch(items, tokenizer, device)
    target = torch.tensor(targets, device=device)
    loader = torch.utils.data.DataLoader(list(range(len(items))), batch_size=len(items), shuffle=True, drop_last=True)
    batches = iter(loader)
    for step in range(steps):
        if step % 10 == 0 and time.monotonic() > deadline - 10:
            break
        lr = 1e-4 * (step / (steps * .5) if step < steps * .5 else .5 * (1. + math.cos(math.pi * (step - steps * .5) / (steps * .5))))
        for group in optimizer.param_groups:
            group['lr'] = lr
        try:
            order = next(batches)
        except StopIteration:
            batches = iter(loader)
            order = next(batches)
        order = order.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            logits = model(**{k: v[order] for k, v in batch.items()}).logits
            loss = torch.nn.functional.cross_entropy(logits, target[order], reduction='none').mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    if step < steps - 1:
        return -1., 10.
    model.eval()
    predictions = []
    losses = []
    with torch.inference_mode():
        for start in range(0, len(validation), 128):
            batch = _batch(validation[start:start + 128], tokenizer, device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                logits = model(**batch).logits.float()
            predictions.extend(logits.argmax(-1).cpu().tolist())
            losses.extend(torch.nn.functional.cross_entropy(logits, torch.tensor(val_y[start:start+128], device=device), reduction='none').cpu().tolist())
    acc = float(np.mean(np.asarray(predictions) == val_y))
    return acc, float(np.mean(losses))


def _alignment(model, pool_items, pool_y, validation, val_y, tokenizer, device):
    model.eval()
    def losses():
        values = []
        with torch.inference_mode():
            for start in range(0, len(pool_items), 128):
                batch = _batch(pool_items[start:start + 128], tokenizer, device)
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                    logits = model(**batch).logits.float()
                target = torch.tensor(pool_y[start:start+128], device=device)
                values.extend(torch.nn.functional.cross_entropy(logits, target, reduction='none').cpu().tolist())
        return np.array(values)
    before = losses()
    model.zero_grad(set_to_none=True)
    count = min(1536, len(validation))
    validation_indices=np.linspace(0,len(validation)-1,count,dtype=int)
    validation=[validation[i] for i in validation_indices]
    val_y=val_y[validation_indices]
    for start in range(0, count, 64):
        batch = _batch(validation[start:min(start+64,count)], tokenizer, device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            logits = model(**batch).logits.float()
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(val_y[start:min(start+64,count)], device=device), reduction='sum') / count
        loss.backward()
    norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]))
    rate = .05 / max(float(norm), 1e-8)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.add_(parameter.grad, alpha=-rate)
    model.zero_grad(set_to_none=True)
    after = losses()
    return (before - after) / .05


def _pack_group(group, tokenizer, pair, max_len):
    def combine(rows):
        row={'text_a':' '.join(r['text_a'] for r in rows),'label':int(rows[0]['label'])}
        if pair: row['text_b']=' '.join(r['text_b'] for r in rows)
        return row
    packed=combine(group)
    fields=[packed['text_a']]+([packed['text_b']] if pair else [])
    if all(field.strip() for field in fields) and len(tokenizer(*fields)['input_ids'])<=max_len:
        return packed
    if len(tokenizer(*fields)['input_ids'])>max_len and len(group)>1:
        lengths=[]
        for row in group:
            length=len(tokenizer(row['text_a'],add_special_tokens=False)['input_ids'])
            if pair: length+=len(tokenizer(row['text_b'],add_special_tokens=False)['input_ids'])
            lengths.append(length)
        budget=max_len-(3 if pair else 2)
        lo,hi=0,max(lengths)
        while lo<hi:
            mid=(lo+hi+1)//2
            if sum(min(length,mid) for length in lengths)<=budget: lo=mid
            else: hi=mid-1
        allocation=[min(length,lo) for length in lengths]
        remaining=budget-sum(allocation)
        for i,length in enumerate(lengths):
            if remaining>0 and allocation[i]<length:
                allocation[i]+=1;remaining-=1
        shortened=[]
        for row,capacity in zip(group,allocation):
            if capacity<(2 if pair else 1): continue
            shortened.append(_clip_record(row,tokenizer,pair,capacity+(3 if pair else 2)))
        if shortened: packed=combine(shortened)
    return _clip_record(packed,tokenizer,pair,max_len)


def _clip_record(record, tokenizer, pair, max_len):
    texts = [str(record['text_a']).strip() or '.']
    if pair:
        texts.append(str(record['text_b']).strip() or '.')
    if max_len < (5 if pair else 3):
        row={'text_a':'\u200b','label':int(record['label'])}
        if pair: row['text_b']='\u200b'
        return row
    ids = [tokenizer(t,add_special_tokens=False)['input_ids'] for t in texts]
    available = max_len - (3 if pair else 2)
    if sum(map(len,ids)) > available:
        for attempt in range(12):
            if pair:
                first = min(len(ids[0]), (available + int(len(ids[0]) > len(ids[1]))) // 2)
                second = min(len(ids[1]),available-first)
                first = min(len(ids[0]),available-second)
                ids = [ids[0][:first],ids[1][:second]]
            else:
                ids = [ids[0][:available]]
            texts = [tokenizer.decode(tokens,skip_special_tokens=True).strip() or '.' for tokens in ids]
            ids = [tokenizer(t,add_special_tokens=False)['input_ids'] for t in texts]
            excess = sum(map(len,ids))-max_len+(3 if pair else 2)
            if excess <= 0:
                break
            available=max(2 if pair else 1,available-excess-1)
        else:
            texts=['.']*len(texts)
    row = {'text_a':texts[0], 'label':int(record['label'])}
    if pair:
        row['text_b']=texts[1]
    return row



def _format(records, candidate, tokenizer, pair, max_len, num_classes):
    chosen, quotas, pack, smoothing = candidate
    result = []
    for c in range(num_classes):
        ci = [i for i in chosen if records[i]['label'] == c]
        quota = int(quotas[c])
        for j in range(quota):
            group = ci[j::quota]
            if not group:
                continue
            limit = min(max_len, 192) if pack == 1 else max_len
            out = _pack_group([records[i] for i in group],tokenizer,pair,limit)
            if smoothing:
                out['label'] = (np.eye(num_classes)[c]*(1-smoothing)+smoothing/num_classes).tolist()
            result.append(out)
    return result



def distill(train: Dataset, num_classes: int, n_distilled_samples: int, max_len: int, seed: int) -> list[dict]:
    started = time.monotonic()
    try:
        with open('/proc/self/stat') as stat_file:
            process_fields = stat_file.read().rsplit(') ',1)[1].split()
        age = time.clock_gettime(time.CLOCK_BOOTTIME) - int(process_fields[19]) / os.sysconf('SC_CLK_TCK')
        started -= max(0.,age)
    except (OSError,ValueError,AttributeError,IndexError):
        started -= 20.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased', local_files_only=True)
    pair = 'text_b' in train.column_names
    if n_distilled_samples <= 0 or len(train) == 0:
        return []
    if len(train)>200000:
        sampled=np.random.default_rng(seed+9741).choice(len(train),100000,replace=False)
        train=train.select(sampled)
    if len(train)<=n_distilled_samples or num_classes==1:
        return [_clip_record(train[i],tokenizer,pair,max_len) for i in range(min(len(train),n_distilled_samples))]
    labels = np.asarray(train['label'])
    validation_idx = np.random.default_rng(seed+9173).permutation(len(train))[:min(4096, max(1, len(train) // 2))]
    available = np.ones(len(train), dtype=bool)
    available[validation_idx] = False
    indices = []
    for c in range(num_classes):
        ix = np.flatnonzero(labels == c)
        rng.shuffle(ix)
        indices.extend(ix[:max(1000, 20000 // num_classes)].tolist())
    rng.shuffle(indices)
    records = _records(indices, train)
    y = np.array([r['label'] for r in records])
    length = min(max_len, 192)
    items = _tokenize(records, tokenizer, pair, length)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=num_classes, local_files_only=True).to(device)
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    features, probs = _train_teacher(model, items, y, tokenizer, device, rng, started)
    torch.use_deterministic_algorithms(False)
    canonical_quotas = _quotas(labels,num_classes,n_distilled_samples,0.)
    canonical = _select(features,probs,y,canonical_quotas*3,seed,.3,'cluster',0)
    reserved = np.asarray(indices)[canonical]
    validation_order = np.random.default_rng(seed+9173).permutation(len(train))
    validation_order = validation_order[~np.isin(validation_order,reserved)]
    validation_budget=min(4096,max(1,len(train)//2))
    validation_quotas=_quotas(labels,num_classes,validation_budget,1.)
    validation_idx=[]
    for c,quota in enumerate(validation_quotas):
        available=validation_order[labels[validation_order]==c]
        validation_idx.extend(available[:int(quota)].tolist())
    validation_idx=np.asarray(validation_idx,dtype=np.int64)
    if len(validation_idx)<min(128,max(1,len(train)//5)):
        return _format(records,(canonical,canonical_quotas,3,0.),tokenizer,pair,max_len,num_classes)
    val_records = _records(validation_idx,train)
    validation = _tokenize(val_records,tokenizer,pair,max_len)
    val_y = np.array([r['label'] for r in val_records])
    validation_order=np.argsort([len(item['input_ids']) for item in validation])
    validation=[validation[i] for i in validation_order]
    val_y=val_y[validation_order]
    keep = np.flatnonzero(~np.isin(np.asarray(indices),validation_idx))
    remap = np.full(len(records),-1,dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    canonical = remap[canonical].tolist()
    records = [records[int(i)] for i in keep]
    items = [items[int(i)] for i in keep]
    y, features, probs = y[keep], features[keep], probs[keep]
    candidates, results = [], []
    settings = [(.3, 'cluster', 0., 0, 3, 0.),
                (.6, 'cluster', 0., 0, 3, 0.)]
    def assess(index, student_seed):
        if student_seed in results[index]:
            return results[index][student_seed]
        formatted = _format(records, candidates[index], tokenizer, pair, max_len, num_classes)
        selected_items = _tokenize(formatted, tokenizer, pair, max_len)
        targets = [r['label'] for r in formatted]
        if targets and isinstance(targets[0], list):
            targets = np.asarray(targets, dtype=np.float16).astype(np.float32).tolist()
        acc, loss = _fit_and_score(model, initial, selected_items, targets, validation, val_y, tokenizer, device, seed=student_seed, deadline=started + 825)
        score = acc - .0001 * min(loss, 3.)
        results[index][student_seed] = score
        print('trial', index, 'seed', student_seed, 'acc', round(acc, 4), 'loss', round(loss, 4),
              'pack', candidates[index][2], 'elapsed', round(time.monotonic() - started, 1), flush=True)
        return score
    def mean_score(index):
        return float(np.mean(list(results[index].values()))) if results[index] else -1.
    for trial, setting in enumerate(settings):
        if trial and time.monotonic() - started > 400:
            break
        quantile, mode, power, jitter, pack, smoothing = setting
        quotas = _quotas(labels, num_classes, n_distilled_samples, power)
        chosen = canonical.copy() if trial == 0 else _select(features, probs, y, quotas * pack, seed + trial, quantile, mode, jitter)
        candidates.append((chosen, quotas, pack, smoothing))
        results.append({})
        assess(trial, 0)
        assess(trial, 3)
    order = [0] + sorted(range(1,len(candidates)), key=mean_score, reverse=True)[:3]
    confirmed = []
    for index in order:
        if confirmed and time.monotonic() - started > 590:
            break
        for student_seed in [1, 2, 4]:
            assess(index, student_seed)
        confirmed.append(index)
    best = max(confirmed, key=mean_score)
    feedback_idx = []
    for c in range(num_classes):
        if not np.any(y == c): continue
        ix = np.flatnonzero((y == c) & (probs[:, c] >= np.quantile(probs[y == c, c], .5)))
        feedback_idx.extend(rng.choice(ix, min(len(ix), 4000 // num_classes), replace=False).tolist())
    feedback_idx = np.array(feedback_idx)
    feedback_scores = np.zeros(len(feedback_idx))
    used_feedback = 0
    for student_seed in [0, 3]:
        if time.monotonic() - started > 640:
            break
        formatted = _format(records, candidates[best], tokenizer, pair, max_len, num_classes)
        selected_items = _tokenize(formatted, tokenizer, pair, max_len)
        targets = [r['label'] for r in formatted]
        _fit_and_score(model, initial, selected_items, targets, validation, val_y, tokenizer, device,
                       seed=student_seed, deadline=started+825)
        values = _alignment(model, [items[i] for i in feedback_idx], y[feedback_idx], validation, val_y, tokenizer, device)
        feedback_scores += (values - values.mean()) / max(values.std(), 1e-8)
        used_feedback += 1
    ranked_feedback = feedback_idx[np.argsort(-feedback_scores)] if used_feedback else []
    print('feedback completed', used_feedback, 'elapsed', round(time.monotonic()-started, 1), flush=True)
    mutants = []
    for iteration in range(4):
        if time.monotonic() - started > 720:
            break
        parent = best
        pc, quotas, pack, smoothing = candidates[parent]
        chosen = pc.copy()
        if used_feedback:
            for replacement in range(max(1, n_distilled_samples // 5)):
                fresh = [int(i) for i in ranked_feedback[:250] if int(i) not in chosen]
                if not fresh:
                    break
                new = int(rng.choice(fresh[:(30 if iteration % 2 == 0 else 250)]))
                positions = np.flatnonzero(y[chosen] == y[new])
                if not len(positions):
                    continue
                distances = np.sum((features[np.array(chosen)[positions]] - features[new]) ** 2, axis=1)
                position = int(rng.choice(positions[np.argsort(distances)[:min(3, len(positions))]]))
                chosen[position] = new
        else:
            for position in rng.choice(len(chosen), max(1, n_distilled_samples // 5), replace=False):
                old = chosen[position]
                c = y[old]
                ix = np.flatnonzero((y == c) & (probs[:, c] >= np.quantile(probs[y == c, c], .2)))
                ix = np.setdiff1d(ix, chosen)
                if len(ix):
                    chosen[position] = int(rng.choice(ix))
        candidates.append((chosen, quotas, pack, smoothing))
        results.append({})
        index = len(candidates) - 1
        assess(index, 0)
        assess(index, 3)
        mutants.append(index)
    order = sorted(mutants, key=mean_score, reverse=True)[:2]
    for index in order:
        if time.monotonic() - started > 780:
            break
        for student_seed in [1, 2, 4]:
            assess(index, student_seed)
        confirmed.append(index)
    best = max(confirmed, key=mean_score)
    if mean_score(best)<mean_score(0)+.003:
        best=0
    print('selected', best, 'score', round(mean_score(best), 4), 'scores', results[best], flush=True)
    return _format(records, candidates[best], tokenizer, pair, max_len, num_classes)
