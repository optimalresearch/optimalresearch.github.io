"""Task-aware coreset search with an independent training-data validation split."""
from __future__ import annotations
import time
_MODULE_STARTED=time.monotonic()
import os, math
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, set_seed
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


def distill(train, num_classes, n_distilled_samples, max_len, seed):
    started=_MODULE_STARTED
    os.environ['TOKENIZERS_PARALLELISM']='false'
    torch.set_num_threads(8)
    rng=np.random.RandomState(seed)
    pair='text_b' in train.column_names
    if time.monotonic()-started>700:
        return _late_distill(train,num_classes,n_distilled_samples,max_len,pair,rng)
    all_y=np.asarray(train['label'],dtype=np.int64)
    tok=AutoTokenizer.from_pretrained('bert-base-uncased',local_files_only=True)
    if num_classes==1 or len(train)<=n_distilled_samples+max(8,2*num_classes):
        return _small_distill(train,all_y,tok,num_classes,n_distilled_samples,max_len,pair,rng)
    perm=rng.permutation(len(train))
    nv=min(4096,max(200,len(train)//8),len(train)//4,len(train)-n_distilled_samples)
    valid_ids=perm[:nv].tolist()
    pool_ids=perm[nv:nv+24000].tolist()
    pool_set=set(pool_ids);valid_set=set(valid_ids)
    counts=np.bincount(all_y[pool_ids],minlength=num_classes)
    for c in range(num_classes):
        entire=np.flatnonzero(all_y==c)
        minimum=min(n_distilled_samples//num_classes,max(1,len(entire)//2),len(entire))
        need=max(0,minimum-int(counts[c]))
        if need:
            remaining=[int(i) for i in entire if int(i) not in pool_set]
            rng.shuffle(remaining)
            remaining.sort(key=lambda i:i in valid_set)
            extra=remaining[:need]
            pool_ids.extend(extra);pool_set.update(extra);valid_set.difference_update(extra)
    valid=[train[int(i)] for i in valid_ids if i in valid_set]
    pool=[train[int(i)] for i in pool_ids]
    for record in pool:
        if not record['text_a'].strip():record['text_a']='.'
        if pair and not record['text_b'].strip():record['text_b']='.'
    y=np.array([int(r['label']) for r in pool],dtype=np.int64)
    length=min(max_len,128)
    def encode(rows,limit=None):
        z=tok([r['text_a'] for r in rows],[r['text_b'] for r in rows] if pair else None,truncation=True,max_length=length if limit is None else limit)
        return [{k:v[i] for k,v in z.items()} for i in range(len(rows))]
    epool=encode(pool)
    if time.monotonic()-started>650:
        return _small_distill(pool,y,tok,num_classes,n_distilled_samples,length,pair,rng)
    ev=encode(valid,512)
    if time.monotonic()-started>650:
        return _small_distill(pool,y,tok,num_classes,n_distilled_samples,length,pair,rng)
    valid_order=np.argsort([len(r['input_ids']) for r in ev])
    ev=[ev[int(i)] for i in valid_order]
    valid=[valid[int(i)] for i in valid_order]
    yt=torch.tensor([r['label'] for r in valid],device='cuda')
    byclass=[np.flatnonzero(y==c) for c in range(num_classes)]
    set_seed(seed)
    model=AutoModelForSequenceClassification.from_pretrained('bert-base-uncased',num_labels=num_classes,local_files_only=True).cuda()
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    def collate(rs):return tok.pad(rs,padding=True,pad_to_multiple_of=8,return_tensors='pt')
    vbatches=[collate(ev[s:s+128]).to('cuda') for s in range(0,len(ev),128)]
    prior=np.bincount(all_y,minlength=num_classes).astype(float)
    prior/=prior.sum()
    history=[]
    def log(*parts):
        pass
    def quotas(power):
        weights=prior**power;weights[prior==0]=0.;weights/=weights.sum()
        available=np.asarray([len(v) for v in byclass])
        q=np.minimum(available,np.maximum(1,np.floor(weights*n_distilled_samples).astype(int)))
        while q.sum()<n_distilled_samples:
            eligible=np.flatnonzero(q<available)
            if not len(eligible):break
            q[eligible[np.argmax((weights*n_distilled_samples-q)[eligible])]]+=1
        while q.sum()>n_distilled_samples:
            ix=np.where(q>1)[0];q[ix[np.argmax(q[ix]-weights[ix]*n_distilled_samples)]]-=1
        return q
    def select(method,cut=0.25,power=0.,trialseed=0):
        q=quotas(power)
        selected=[]
        for c in range(num_classes):
            ix=byclass[c]
            if not len(ix) or not q[c]:continue
            keep=ix[probs[ix,c]>=max(1/num_classes,np.quantile(probs[ix,c],cut))]
            if len(keep)<q[c]:keep=ix
            k=min(int(q[c]),len(keep))
            if method=='random':
                chosen=rng.choice(keep,k,replace=False).tolist()
            elif method=='herd':
                target=x[keep].mean(0);running=np.zeros(x.shape[1]);chosen=[]
                for it in range(k):
                    d=((x[keep]-((it+1)*target-running))**2).sum(1)
                    d[np.isin(keep,chosen)]=1e9
                    pos=int(keep[d.argmin()]);chosen.append(pos);running+=x[pos]
            else:
                feats=x[keep]
                if method=='gradient':
                    residual=probs[keep]-np.eye(num_classes)[y[keep]]
                    feats=normalize((residual[:,:,None]*x[keep,None,:]).reshape(len(keep),-1))
                km=KMeans(k,random_state=trialseed,n_init=3).fit(feats)
                chosen=[]
                for center in km.cluster_centers_:
                    d=((feats-center)**2).sum(1)
                    d[np.isin(keep,chosen)]=1e9
                    chosen.append(int(keep[d.argmin()]))
            selected.extend(chosen)
        return selected
    def contrast(trialseed):
        if not pair:return None
        groups=defaultdict(dict)
        for i,r in enumerate(pool):
            if probs[i,y[i]]>.60:
                old=groups[r['text_a']].get(int(y[i]))
                if old is None or probs[i,y[i]]>probs[old,y[old]]:groups[r['text_a']][int(y[i])]=i
        groups=[list(g.values()) for g in groups.values() if len(g)==num_classes]
        k=n_distilled_samples//num_classes
        if len(groups)<k:return None
        gx=normalize(np.array([x[g].mean(0) for g in groups]))
        km=KMeans(k,random_state=trialseed,n_init=3).fit(gx)
        selected=[];used=set()
        for center in km.cluster_centers_:
            for j in np.argsort(((gx-center)**2).sum(1)):
                if int(j) not in used:used.add(int(j));selected.extend(groups[j]);break
        return selected
    def evaluate(chosen,smooth,s):
        set_seed(s)
        model.load_state_dict(initial)
        if s==0:
            head=torch.empty(model.classifier.weight.shape,device='cpu').normal_(0.,.02)
            model.classifier.weight.data.copy_(head.to('cuda'))
        else:
            model.classifier.weight.data.normal_(0.,.02)
        model.classifier.bias.data.zero_()
        records=[]
        for i in chosen:
            r=dict(epool[i])
            r['labels']=(np.eye(num_classes)[y[i]]*(1-smooth)+smooth/num_classes).astype(np.float16).astype(np.float32).tolist()
            records.append(r)
        loader=DataLoader(records,batch_size=len(records),shuffle=True,drop_last=True,collate_fn=collate)
        it=iter(loader)
        no_decay=['bias','LayerNorm.weight']
        opt=torch.optim.AdamW([
            {'params':[p for n,p in model.named_parameters() if not any(nd in n for nd in no_decay)],'weight_decay':.01},
            {'params':[p for n,p in model.named_parameters() if any(nd in n for nd in no_decay)],'weight_decay':0.}],lr=1e-4)
        model.train()
        for step in range(200):
            if step%20==0 and time.monotonic()-started>830:
                del opt
                return -1.,0.
            try:b=next(it)
            except StopIteration:it=iter(loader);b=next(it)
            b={k:v.to('cuda') for k,v in b.items()};target=b.pop('labels')
            fac=step/100 if step<100 else .5*(1+math.cos(math.pi*(step-100)/100))
            for g in opt.param_groups:g['lr']=1e-4*fac
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=torch.nn.functional.cross_entropy(model(**b).logits,target)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        model.eval();outs=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for b in vbatches:outs.append(model(**b).logits.float())
        out=torch.cat(outs)
        acc=(out.argmax(-1)==yt).float().mean().item()
        ce=torch.nn.functional.cross_entropy(out,yt).item()
        del opt
        return acc-.001*ce,acc
    evaluate_one=evaluate
    cache={}
    recent_cost=[0.]
    exhausted=[False]
    def evaluate(chosen,smooth,unused_seed):
        key=(tuple(chosen),smooth)
        if key in cache:return cache[key]
        if cache and time.monotonic()-started+1.25*recent_cost[0]>820:
            exhausted[0]=True
            return -1.,0.
        before=time.monotonic()
        runs=[evaluate_one(chosen,smooth,ss) for ss in range(5)]
        if any(result[0]<-.5 for result in runs):
            exhausted[0]=True
            cache[key]=(-1.,0.)
            return cache[key]
        recent_cost[0]=time.monotonic()-before
        score=float(np.mean([r[0] for r in runs]));acc=float(np.mean([r[1] for r in runs]))
        cache[key]=(score,acc)
        log('five_seed_candidate',[round(r[1],4) for r in runs],round(acc,4),round(recent_cost[0],1),round(time.monotonic()-started,1))
        return score,acc
    def build_teacher(member):
        model.load_state_dict(initial)
        set_seed(seed if member==0 else seed+1000+member)
        if member:
            model.classifier.weight.data.normal_(0.,.02)
            model.classifier.bias.data.zero_()
        opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
        steps=[400,200,400,600,300,400][member%6]
        model.train()
        for step in range(steps):
            if member%2:
                available=[c for c in range(num_classes) if len(byclass[c])]
                ix=np.array([int(rng.choice(byclass[int(rng.choice(available))])) for _ in range(32)])
            else:ix=rng.choice(len(pool),32,replace=len(pool)<32)
            b=collate([epool[i] for i in ix]).to('cuda')
            target=torch.tensor(y[ix],device='cuda')
            opt.param_groups[0]['lr']=3e-5*min((step+1)/40,1)*max(.1,(steps-step)/(steps-40))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=torch.nn.functional.cross_entropy(model(**b).logits,target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        del opt
        model.eval()
        features=[]; probabilities=[]
        for st in range(0,len(pool),128):
            b=collate(epool[st:st+128]).to('cuda')
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                out=model.bert(**b)
                features.append(out.last_hidden_state[:,0].float().cpu().numpy())
                probabilities.append(model.classifier(out.pooler_output).float().softmax(-1).cpu().numpy())
        x=normalize(np.concatenate(features))
        probs=np.concatenate(probabilities)
        log('teacher_finished',member,round(time.monotonic()-started,1))
        return x,probs
    best=None;bestscore=-1e9
    seen=set()
    for member in range(6):
        if member and (time.monotonic()-started>510 or exhausted[0]):break
        x,probs=build_teacher(member)
        options=[('kmeans',[.25,.25,.5,.25,.1,.75][member],.5 if member%2 else 0.,.1 if member%2 else 0.),
                 ('contrast' if pair else 'herd',.25,.5 if member%2 else 0.,0.)]
        if member==0:
            options.append(('contrast' if pair else 'herd',.25,.5,0.))
        for method,cut,power,smooth in options:
            if history and (time.monotonic()-started>600 or exhausted[0]):break
            chosen=contrast(seed+member) if method=='contrast' else select(method,cut,power,seed+member)
            if chosen is None:chosen=select('herd',cut,power,seed+member)
            key=(tuple(sorted(chosen)),smooth)
            if key in seen:continue
            seen.add(key)
            score0,acc0=evaluate(chosen,smooth,0)
            score1,acc1=evaluate(chosen,smooth,1)
            h={'chosen':chosen,'smooth':smooth,'scores':[score0,score1],'accs':[acc0,acc1],'x':x,'probs':probs,'tid':member}
            history.append(h);score=np.mean(h['scores'])
            if score>bestscore:best=h;bestscore=score
            log('candidate',member,method,[round(acc0,4),round(acc1,4)],round(bestscore,4),round(time.monotonic()-started,1))
    nearest={}
    for trial in range(20):
        if time.monotonic()-started>800 or exhausted[0]:break
        ranked=sorted(history,key=lambda h:np.mean(h['scores']),reverse=True)
        rank=int(rng.choice(min(3,len(ranked)))) if trial%3 else 0
        parent=ranked[rank]
        chosen=parent['chosen'].copy();smooth=parent['smooth']
        x=parent['x'];probs=parent['probs']
        if trial%5==4:smooth=float(rng.choice([0.,.05,.1,.2]))
        for j in rng.choice(len(chosen),max(1,len(chosen)//15),replace=False):
            old=chosen[j];c=y[old];key=(parent['tid'],old)
            if key not in nearest:
                ix=byclass[c];ix=ix[probs[ix,c]>.5]
                if not len(ix):ix=byclass[c]
                nearest[key]=ix[np.argsort(((x[ix]-x[old])**2).sum(1))[:100]]
            for _ in range(20):
                pos=int(rng.choice(nearest[key]))
                if pos not in chosen:break
            chosen[j]=pos
        key=(tuple(sorted(chosen)),smooth)
        if key in seen:continue
        seen.add(key)
        score0,acc0=evaluate(chosen,smooth,0)
        score1,acc1=evaluate(chosen,smooth,1)
        h={'chosen':chosen,'smooth':smooth,'scores':[score0,score1],'accs':[acc0,acc1],'x':x,'probs':probs,'tid':parent['tid']}
        history.append(h);score=np.mean(h['scores'])
        if score>bestscore:best=h;bestscore=score
        log('mutation',trial,[round(acc0,4),round(acc1,4)],round(bestscore,4),round(time.monotonic()-started,1))
    finalists=sorted(history,key=lambda h:np.mean(h['scores']),reverse=True)[:4]
    for ss,number,limit in [(2,4,755),(3,2,810)]:
        finalists=sorted(finalists,key=lambda h:np.mean(h['scores']),reverse=True)[:number]
        completed=[]
        for h in finalists:
            if time.monotonic()-started>limit:break
            score,acc=evaluate(h['chosen'],h['smooth'],ss)
            h['scores'].append(score);h['accs'].append(acc);completed.append(h)
            log('recheck',ss,[round(v,4) for v in h['accs']],round(time.monotonic()-started,1))
        if completed:finalists=completed
        else:break
    best=max(finalists,key=lambda h:np.mean(h['scores'])) if finalists else best
    log('selected',best['accs'],best['smooth'],round(time.monotonic()-started,1))
    result=[]
    for i in best['chosen']:
        c=int(y[i]);smooth=best['smooth']
        label=(np.eye(num_classes)[c]*(1-smooth)+smooth/num_classes).tolist() if smooth else c
        result.append(_safe_record(tok,pool[i]['text_a'],pool[i].get('text_b'),label,length,pair))
    return result


def _safe_record(tokenizer, text_a, text_b, label, max_len, pair):
    """Round-trip the exact BERT view, retaining unknown and literal special tokens."""
    a=text_a if isinstance(text_a,str) and text_a.strip() else '.'
    b=(text_b if isinstance(text_b,str) and text_b.strip() else '.') if pair else None
    encoded=tokenizer(a,b,truncation=True,max_length=max_len)
    ids=encoded['input_ids']
    if pair:
        boundary=next(i for i,t in enumerate(encoded['token_type_ids']) if t==1)
        aa=ids[1:boundary-1];bb=ids[boundary:-1]
    else:aa=ids[1:-1];bb=None
    for _ in range(max_len+1):
        a=tokenizer.decode(aa,skip_special_tokens=False,clean_up_tokenization_spaces=False).strip() or '.'
        b=(tokenizer.decode(bb,skip_special_tokens=False,clean_up_tokenization_spaces=False).strip() or '.') if pair else None
        count=len(tokenizer(a,b)['input_ids'])
        if count<=max_len:
            result={'text_a':a,'label':label}
            if pair:result['text_b']=b
            return result
        if pair and len(bb)>len(aa) and len(bb)>1:bb.pop()
        elif len(aa)>1:aa.pop()
        elif pair and len(bb)>1:bb.pop()
        else:break
    # The supplied length is at least the length of one real sample.
    result={'text_a':'.','label':label}
    if pair:result['text_b']='.'
    return result


def _small_distill(train,labels,tokenizer,num_classes,budget,max_len,pair,rng):
    chosen=[]
    for c in range(num_classes):
        candidates=np.flatnonzero(labels==c).tolist();rng.shuffle(candidates)
        quota=budget//num_classes+(c<budget%num_classes)
        chosen.extend(candidates[:quota])
    if len(chosen)<min(budget,len(train)):
        used=set(chosen)
        rest=[i for i in range(len(train)) if i not in used];rng.shuffle(rest)
        chosen.extend(rest[:min(budget,len(train))-len(chosen)])
    records=[]
    for i in chosen[:budget]:
        row=train[int(i)]
        records.append(_safe_record(tokenizer,row['text_a'],row.get('text_b'),int(row['label']),max_len,pair))
    return records


def _late_distill(train,num_classes,budget,max_len,pair,rng):
    tokenizer=AutoTokenizer.from_pretrained('bert-base-uncased',local_files_only=True)
    sampled=[];seen=set();target=min(len(train),2000)
    while len(sampled)<target:
        i=int(rng.randint(len(train)))
        if i not in seen:
            seen.add(i);sampled.append(train[i])
    labels=np.asarray([int(row['label']) for row in sampled],dtype=np.int64)
    return _small_distill(sampled,labels,tokenizer,num_classes,budget,min(max_len,128),pair,rng)
