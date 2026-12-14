"""Deployable option-wise retrieval, full development processing without labels."""
import gc
from pathlib import Path
import argparse
from prepare_option_dev import (FOLDER,FORMAT,INPUT,KEYS,design,render_query,locked_ranks,
    ROOT,DEST,read,rows,ensure,sha,write,save_rows,utc,verify)
from offline_probe import add_prompt,seal,run_offline
from prepare_local_reader import prompt
from cross_dataset import validate_input,chunks_for,ordinary_query
from retrieval import embed_texts,rerank_scores
OUT=FOLDER/'retrieval'
LOCK=OUT/'routes.lock.json'
READER=FOLDER/'reader'

def routing(ids,logits,per_option):
    import math
    ensure(len(ids)>=5 and len(set(ids))==len(ids) and set(per_option)==set(KEYS),'Unexpected pool')
    def rank(values):
        ensure(len(values)==len(ids) and all(math.isfinite(v) for v in values),'Bad scores')
        return [k for k,v in sorted(zip(ids,values,strict=True),key=lambda x:(-x[1],x[0]))]
    full=rank(logits)
    leaders={k:rank(per_option[k])[0] for k in KEYS}
    diverse=set(leaders.values())
    for v in full:
        if len(diverse)==5:break
        diverse.add(v)
    c,h=sorted(full[:5]),sorted(diverse)
    ensure(len(h)==len(c)==5 and len(set(c)&set(h))>=1,'Evidence capacity')
    return c,h,leaders

def retrieve():
    design();verify()
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer,AutoModelForSequenceClassification
    torch.manual_seed(4221);np.random.seed(4221);torch.set_num_threads(4)
    ensure(torch.cuda.is_available(),'CUDA unavailable')
    units=rows(INPUT)
    prev={r['qid']:r for r in locked_ranks() if r['group']=='detectiveqa'}
    ensure(not LOCK.exists(),'Existing rank lock')
    OUT.mkdir(exist_ok=True)
    embed=ROOT/'models/embedding'
    tok=AutoTokenizer.from_pretrained(embed,local_files_only=True)
    mdl=AutoModel.from_pretrained(embed,local_files_only=True,dtype=torch.float16).to('cuda').eval()
    stage=[]
    for j,q in enumerate(units):
        qid=q['qid'];name=OUT/f'blocks_{j:03d}.json'
        if q['dataset']=='quality':
            validate_input(q)
            ensure(ordinary_query(q)==render_query(q,0),'Baseline query drift')
            chunks=chunks_for(q,tok,512)
            vecs=embed_texts([c['text'] for c in chunks],mdl,tok)
            scores=vecs@embed_texts([render_query(q,0)],mdl,tok)[0]
            ensure(np.isfinite(scores).all(),'Nonfinite dense score')
            ids=sorted(range(len(chunks)),key=lambda i:(-float(scores[i]),i))[:50]
        else:
            ensure(qid in prev and q['dataset']=='detectiveqa','Missing DQ development record')
            old=prev[qid]
            chunks=read(DEST/'retrieval'/old['path']);ids=old['ids']
        if name.exists():ensure(read(name)==chunks,'Interrupted chunk mismatch')
        else:write(name,chunks)
        stage.append((q,ids,name))
        if (j+1)%20==0:print('dense',j+1,flush=True)
    del mdl;gc.collect();torch.cuda.empty_cache()
    rerank=ROOT/'models/reranker'
    tok=AutoTokenizer.from_pretrained(rerank,local_files_only=True)
    mdl=AutoModelForSequenceClassification.from_pretrained(rerank,local_files_only=True,dtype=torch.float16).to('cuda').eval()
    ranked=[]
    for j,(q,ids,path) in enumerate(stage,1):
        chunks=read(path)
        pool=[chunks[i]['text'] for i in ids]
        joint=rerank_scores(render_query(q,0),pool,mdl,tok)
        per={k:rerank_scores(q['question']+'\n'+q['options'][k],pool,mdl,tok) for k in KEYS}
        c,h,leaders=routing(ids,joint,per)
        if q['dataset']=='detectiveqa':ensure(c==prev[q['qid']]['picks']['C'],'Prior C selection drift')
        ranked.append({'qid':q['qid'],'file':path.name,'ids':ids,'joint':joint,'per_option':per,'leaders':leaders,'C':c,'H':h})
        if j%10==0:print('reranked',j,flush=True)
    save_rows(OUT/'ranked.jsonl',ranked)
    write(LOCK,{'utc':utc(),'design':sha(FORMAT),'artifacts':{p.name:sha(p) for p in sorted(OUT.iterdir())}})
    print('Option routes sealed',len(ranked),sha(LOCK))

def get_ranks():
    d=design();lk=read(LOCK)
    ensure(lk['design']==sha(FORMAT) and all(sha(OUT/k)==v for k,v in lk['artifacts'].items()),'Changed retrieval')
    rs=rows(OUT/'ranked.jsonl')
    ensure(len(rs)==len({v['qid'] for v in rs})==118,'Incomplete routes')
    for v in rs:
        ensure(routing(v['ids'],v['joint'],v['per_option'])==(v['C'],v['H'],v['leaders']),'Route replay')
    return {v['qid']:v for v in rs}

def prepare():
    d=design();ranks=get_ranks()
    ensure(not READER.exists(),'Existing queue')
    jobs=[]
    for q in rows(INPUT):
        qid=q['qid'];v=ranks[qid]
        blocks=read(OUT/v['file'])
        contexts={k:[blocks[i]['text'] for i in v[k]] for k in ['C','H']}
        contexts['N']=[]
        if q['dataset']=='quality':
            alt=ranks[d['controls'][qid]]
            other=read(OUT/alt['file'])
            contexts['U']=[other[i]['text'] for i in alt['C']]
        arms={}
        for k,texts in contexts.items():
            arms[k]=[add_prompt(READER,prompt(q['dataset'],render_query(q,j),texts)) for j in range(4)]
        jobs.append({'qid':qid,'arms':arms})
    seal(READER,{'type':'rotation and option-routing development check','controlled_by':sha(FORMAT)},
         jobs,[Path(__file__),FORMAT,INPUT,LOCK])

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['retrieve','prepare','run'])
    a=cli.parse_args().action
    if a=='retrieve':retrieve()
    elif a=='prepare':prepare()
    else:run_offline(READER)
