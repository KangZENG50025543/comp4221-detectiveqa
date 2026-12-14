"""Development-only top-five selector stress test. No access to test labels."""
from __future__ import annotations
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import gc
import math
import re
import sys
import time
import unicodedata
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_transport import read,rows,write,ensure,save_rows,sha,utc
from cross_dataset import validate_input,ordinary_query,chunks_for,require_frozen_hash
from detectiveqa import prefix_for_question,query_text
from retrieval import make_chunks,embed_texts,rerank_scores

SCOUT=ROOT/'dataset_scout_20261013'
MU=SCOUT/'raw/musique/musique_ans_v1.0_dev.jsonl'
CROSS=ROOT/'runs/cross_dataset_dev_20261111_01/prepared'
DQ=ROOT/'data/processed/dev_inputs.jsonl'
SPLIT=ROOT/'configs/split.json'
DEST=ROOT/'runs/selector_dev_20261215'
PLAN=DEST/'protocol.json'
CAP={4:12,3:24,2:64}
METHODS=('C','diverse','near','bridge')
MEASURES={'main':'diverse minus C, mean per-question full support paragraph recall, unseen disjoint 100 MuSiQue development questions. Not an official test.',
          'secondary':'near and bridge vs C, complete coverage, any overlap, budget feasibility, changes, redundancy, per hop; separate DQ 20 dev, prior MuSiQue 24 dev, QuALITY 12 dev context changes only.',
          'interval':'10000 paired within-hop bootstrap resamples, 2.5th and 97.5th percentiles, seed 4221. No inferential claim for selected subsets. No pooling.',
          'decision':'Compare fixed selectors as defined. No parameter tuning or access to formal 44. A context change is not an answer gain.'}

def normal(v):
    return ' '.join(unicodedata.normalize('NFKC',v).casefold().split())

def signatures(x):
    return ({str(t['id']) for t in x['question_decomposition']},
            {normal(p['paragraph_text']) for p in x['paragraphs']},
            {normal(p['title']) for p in x['paragraphs']},{normal(x['question'])})

def rankkey(x):
    return hashlib.sha256(('dq-4221-set-v1:'+x['id']).encode()).hexdigest()

def screen(raw,previous):
    old=[x for x in raw if 'musique:'+x['id'] in previous]
    ensure(len(old)==33==len(previous),'Prior sample must be fully identified')
    sig={x['id']:signatures(x) for x in raw}
    ensure(len(sig)==len(raw)==2417,'Unexpected development source')
    occupied=[set.union(*(sig[x['id']][i] for x in old)) for i in range(4)]
    added=[set() for _ in range(4)]
    log=[];chosen=[]
    for hops,n in CAP.items():
        count=0
        for q in sorted((z for z in raw if len(z['question_decomposition'])==hops),key=rankkey):
            vals=sig[q['id']]
            reason=None
            if 'musique:'+q['id'] in previous:reason='prior_id'
            for prefix,occupied_sets in [('prior',occupied),('within_new',added)]:
                for j,name in enumerate(('component','body','title','question')):
                    if not reason and vals[j]&occupied_sets[j]:reason=prefix+'_'+name
            if not reason and count>=n:reason='stratum_full'
            if not reason:
                reason='selected'
                chosen.append(q)
                for j,s in enumerate(vals):added[j].update(s)
                count+=1
            log.append({'source':q['id'],'hops':hops,'first_reason':reason})
        ensure(count==n,'Insufficient eligible questions for precommitted quotas')
    ensure(len(log)==len(raw) and len(chosen)==sum(CAP.values()),'Strata coverage')
    return chosen,log

def model_paths():
    return [p for name in ('embedding','reranker') for p in sorted((ROOT/'models'/name).iterdir())
            if p.is_file() and p.suffix in ('.json','.model','.safetensors','.bin')]

def prepare():
    ensure(not DEST.exists(),'Existing run is immutable')
    ensure(sha(MU)=='15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b','Source mismatch')
    ensure(sha(SPLIT)=='4433ac431e3b08298196e60f627d079800f195fd8bc2aeb39fdd95c092615ea4','Split changed')
    registry=SCOUT/'exposure_registry.json'
    prev=ROOT/'reports/development_exposure_20261111.json'
    previous={r['id'] for r in read(registry)['candidate_samples']}|{r['qid'] for r in read(prev)['supplemental']['samples']}
    previous={k for k in previous if k.startswith('musique:')}
    chosen,log=screen(rows(MU),previous)
    pilot=read(CROSS/'manifest.json')
    for name in ('inputs.jsonl','gold.jsonl'):require_frozen_hash(pilot,name,sha(CROSS/name))
    inputs=[];key=[]
    for q in chosen:
        qid='musique:'+q['id']
        paras=[{'pid':p['idx'],'text':p['title']+'\n'+p['paragraph_text']} for p in q['paragraphs']]
        item={'qid':qid,'dataset':'musique','source_split':'dev','question':q['question'],'options':None,
              'group_id':q['id'],'paragraphs':paras}
        validate_input(item)
        inputs.append(item)
        key.append({'qid':qid,'gold_pids':[p['idx'] for p in q['paragraphs'] if p['is_supporting']],
                    'hops':len(q['question_decomposition'])})
    files=[Path(__file__),ROOT/'src/retrieval.py',ROOT/'src/detectiveqa.py',ROOT/'src/cross_dataset.py',
           SPLIT,DQ,CROSS/'inputs.jsonl',CROSS/'manifest.json',registry,prev,MU]+model_paths()
    files.extend(ROOT/f'data/processed/books/{b}.json' for b in read(SPLIT)['dev_books'])
    ensure(all(p.is_file() for p in files),'Source files missing')
    DEST.mkdir()
    save_rows(DEST/'new_inputs.jsonl',inputs)
    save_rows(DEST/'restricted_gold.jsonl',key)
    save_rows(DEST/'selection_log.jsonl',log)
    files.extend([DEST/'new_inputs.jsonl',DEST/'selection_log.jsonl'])
    plan={'utc':utc(),'screening':'Exclude matching prior IDs, decomposition IDs, normalized titles, paragraph bodies, or questions. Same cross-item exclusions within the fresh sample. Greedy SHA-256 order, longest chains first. Quotas chosen after eligibility counts, not outcomes.',
          'hops':CAP,'first_reason':dict(Counter(r['first_reason'] for r in log)),'seen_ids':sorted(previous),
          'groups':{'musique_new':100,'musique_pilot':24,'quality':12,'detectiveqa':20},
          'methods':list(METHODS),'settings':'BGE dense min(50,N), rerank once, select min(5,N) in source order. C raw logits. Others 0.75 min-max relevance +/- 0.25 max positive cosine to any chosen block. Minus for diverse, plus for near. Bridge plus TF-IDF cosine on non-query terms, within-pool smoothed IDF, binary TF, Latin words and CJK character bigrams. Ties by logit then ascending document index.',
          'diagnostic':MEASURES,'seed':4221,'chunk_cap':512,
          'ordinary':{p.relative_to(ROOT).as_posix():sha(p) for p in files},
          'label_hashes':{p.relative_to(ROOT).as_posix():sha(p) for p in [DEST/'restricted_gold.jsonl',CROSS/'gold.jsonl',ROOT/'data/restricted/dev_gold.jsonl']}}
    write(PLAN,plan)
    write(DEST/'protocol.lock.json',{'sha256':sha(PLAN)})
    print('Locked development protocol',sha(PLAN),plan['groups'],plan['first_reason'])

def verify(check_labels=False):
    ensure(sha(PLAN)==read(DEST/'protocol.lock.json')['sha256'],'Protocol changed')
    p=read(PLAN)
    files=p['ordinary'].copy()
    if check_labels:files.update(p['label_hashes'])
    for name,h in files.items():ensure(sha(ROOT/name)==h,'Source changed '+name)
    return p

def ordinary():
    split=read(SPLIT)
    dev=rows(DQ)
    ensure(len(dev)==len(split['dev_ids'])==20 and {x['qid'] for x in dev}==set(split['dev_ids']),'Development boundary')
    for q in dev:
        ensure(set(q)=={'qid','question','options','book_id','cutoff_exclusive','prefix_paragraphs'}
               and q['book_id'] in split['dev_books'] and q['prefix_paragraphs']==q['cutoff_exclusive']-1,'Ordinary fields')
        prefix=prefix_for_question(read(ROOT/f'data/processed/books/{q["book_id"]}.json'),q['cutoff_exclusive'])
        yield 'detectiveqa',q['qid'],query_text(q),prefix,None
    for f,new in [(CROSS/'inputs.jsonl',False),(DEST/'new_inputs.jsonl',True)]:
        for x in rows(f):
            validate_input(x)
            group='quality' if x['dataset']=='quality' else ('musique_new' if new else 'musique_pilot')
            yield group,x['qid'],ordinary_query(x),x['paragraphs'],x

def terms(text):
    for w in re.findall(r'[a-z0-9]+|[\u3400-\u9fff]+',normal(text)):
        if w[0].isascii():
            if len(w)>1:yield w
        else:
            for i in range(len(w)-1):yield w[i:i+2]

def lexical(query,texts):
    import numpy as np
    excluded=set(terms(query))
    docs=[set(terms(t))-excluded for t in texts]
    freq=Counter(token for d in docs for token in d)
    vocab=sorted(freq)
    x=np.array([[float(w in d)*(1+math.log((len(docs)+1)/(freq[w]+1))) for w in vocab] for d in docs],dtype=np.float64)
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    return x@x.T

def choose(ids,scores,sim,lex):
    import numpy as np
    vals=np.asarray(scores,dtype=float)
    ensure(len(ids)==len(set(ids))==len(vals)>0 and np.isfinite(vals).all(),'Candidate mismatch')
    for a in [sim,lex]:
        ensure(a.shape==(len(ids),len(ids)) and np.isfinite(a).all(),'Cosine mismatch')
    span=vals.max()-vals.min()
    rel=(vals-vals.min())/span if span>0 else vals*0
    result={}
    for method in METHODS:
        chosen=[]
        matrix=lex if method=='bridge' else sim
        def score(j):
            if method=='C':return vals[j]
            s=max([0.0]+[float(matrix[j,k]) for k in chosen])
            return .75*rel[j]+(-.25 if method=='diverse' else .25)*s
        while len(chosen)<min(5,len(ids)):
            j=min((i for i in range(len(ids)) if i not in chosen),key=lambda i:(-score(i),-vals[i],ids[i]))
            chosen.append(j)
        result[method]=sorted(ids[i] for i in chosen)
    return result

def run():
    protocol=verify()
    out=DEST/'retrieval'
    ensure(not out.exists(),'Use a separate directory for a rerun')
    import numpy as np
    import torch
    from transformers import AutoTokenizer,AutoModel,AutoModelForSequenceClassification
    ensure(torch.cuda.is_available(),'CUDA required')
    torch.manual_seed(4221)
    np.random.seed(4221)
    torch.set_num_threads(4)
    out.mkdir()
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(ROOT/'models/embedding',local_files_only=True)
    mdl=AutoModel.from_pretrained(ROOT/'models/embedding',local_files_only=True,dtype=torch.float16).to('cuda').eval()
    queue=[]
    for j,(group,qid,query,prefix,extra) in enumerate(ordinary()):
        chunks=make_chunks(prefix,tok,512) if extra is None else chunks_for(extra,tok,512)
        ensure([c['id'] for c in chunks]==list(range(len(chunks))),'Chunk position')
        vecs=embed_texts([c['text'] for c in chunks],mdl,tok)
        sim=vecs@embed_texts([query],mdl,tok)[0]
        ensure(np.isfinite(sim).all(),'Bad dense scores')
        ids=sorted(range(len(chunks)),key=lambda x:(-float(sim[x]),x))[:50]
        reduced=vecs[ids]
        path=out/f'blocks_{j:03d}.json'
        write(path,chunks)
        queue.append((group,qid,query,path,ids,[float(sim[k]) for k in ids],reduced@reduced.T))
        if (j+1)%20==0:print('dense',j+1,flush=True)
    ensure(len({r[1] for r in queue})==len(queue) and Counter(r[0] for r in queue)==protocol['groups'],'Input population')
    del mdl
    gc.collect()
    torch.cuda.empty_cache()
    tok=AutoTokenizer.from_pretrained(ROOT/'models/reranker',local_files_only=True)
    mdl=AutoModelForSequenceClassification.from_pretrained(ROOT/'models/reranker',local_files_only=True,dtype=torch.float16).to('cuda').eval()
    ranked=[]
    for j,(group,qid,query,path,ids,dense,sim) in enumerate(queue,1):
        chunks=read(path)
        texts=[chunks[i]['text'] for i in ids]
        logits=rerank_scores(query,texts,mdl,tok)
        lex=lexical(query,texts)
        picks=choose(ids,logits,sim,lex)
        ranked.append({'group':group,'qid':qid,'path':path.name,'ids':ids,'dense':dense,'logits':logits,
                       'sim':sim.tolist(),'lex':lex.tolist(),'picks':picks})
        if j%20==0:print('rerank',j,flush=True)
    save_rows(out/'ranked.jsonl',ranked)
    write(out/'lock.json',{'protocol_sha256':sha(PLAN),'utc':utc(),'gpu':torch.cuda.get_device_name(0),
          'torch':torch.__version__,'seconds':time.perf_counter()-start,
          'files':{f.name:sha(f) for f in sorted(out.iterdir())}})
    print('Locked selections',len(ranked),sha(out/'lock.json'),flush=True)

def locked_ranks():
    out=DEST/'retrieval'
    lock=read(out/'lock.json')
    ensure(lock['protocol_sha256']==sha(PLAN),'Wrong retrieval')
    ensure(all(sha(out/f)==h for f,h in lock['files'].items()),'Changed selections')
    ranked=rows(out/'ranked.jsonl')
    ensure(set(lock['files'])=={'ranked.jsonl'}|{v['path'] for v in ranked},'Coverage mismatch')
    return ranked

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('command',choices=('prepare','run','verify'))
    a=ap.parse_args()
    if a.command=='prepare':prepare()
    elif a.command=='run':run()
    else:verify(True);print('Verified',len(locked_ranks()))
