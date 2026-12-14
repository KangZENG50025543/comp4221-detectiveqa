"""Locked formal retrieval. This module never parses a reference file."""
import gc
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_design import check_design,SITE,book_id
from study_transport import ensure,read,rows,write,sha,utc,save_rows
from detectiveqa import prefix_for_question,query_text
from retrieval import make_chunks,embed_texts,rerank_scores,render_chunk

DEST=SITE/'retrieval'


def formal_inputs(g):
    records=rows(ROOT/'data/restricted/test_inputs.jsonl')
    qmap={r['qid']:r for r in records if r['qid'] in g['ids']}
    ensure(len(qmap)==len(g['ids'])==sum(r['qid'] in g['ids'] for r in records),'Formal question count')
    for q in qmap.values():
        ensure(set(q)=={'qid','question','options','book_id','cutoff_exclusive','prefix_paragraphs'} and
               book_id(q['qid'])==q['book_id'] and q['book_id'] in g['books'],'Ordinary input boundary')
        ensure(q['prefix_paragraphs']==q['cutoff_exclusive']-1 and set(q['options'])==set('ABCD') and
               all(x.strip() for x in [q['question'],*q['options'].values()]),'Invalid question')
    return {i:qmap[i] for i in g['ids']}


def select(ranked,score):
    return sorted(i for i,s in sorted(zip(ranked,score,strict=True),key=lambda z:(-z[1],z[0]))[:5])


def load_records(g):
    lock=read(DEST/'retrieval.lock.json')
    ensure(lock['design_sha256']==sha(SITE/'design.json'),'Retrieval design mismatch')
    files={'selection.jsonl','timing.json','rankings.jsonl'}|{i+'.json' for i in g['ids']}
    ensure(set(lock['hashes'])==files and all(sha(DEST/k)==h for k,h in lock['hashes'].items()),'Retrieval bytes changed')
    records=rows(DEST/'selection.jsonl')
    ensure(len(records)==len(g['ids'])*3 and {(r['qid'],r['condition']) for r in records}==
           {(q,c) for q in g['ids'] for c in 'ABC'},'Incomplete retrieval matrix')
    return {(r['qid'],r['condition']):r for r in records}


def main():
    d,g=check_design()
    cfg=d['model_settings']
    questions=formal_inputs(g)
    if (DEST/'retrieval.lock.json').exists():
        load_records(g)
        print('Already locked')
        return
    import torch
    import numpy as np
    from transformers import AutoModel,AutoModelForSequenceClassification,AutoTokenizer
    ensure(torch.cuda.is_available(),'CUDA unavailable')
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.set_num_threads(4)
    DEST.mkdir(exist_ok=True)
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(ROOT/'models/embedding',local_files_only=True)
    mdl=AutoModel.from_pretrained(ROOT/'models/embedding',local_files_only=True,dtype=torch.float16).to('cuda').eval()
    torch.cuda.reset_peak_memory_stats()
    dense=[]
    stage=[]
    for i,(qid,q) in enumerate(questions.items(),1):
        before=time.perf_counter()
        prefix=prefix_for_question(read(ROOT/f'data/processed/books/{q["book_id"]}.json'),q['cutoff_exclusive'])
        chunks=make_chunks(prefix,tok,cfg['chunk_max_tokens'])
        ensure(all(s['pid']<q['cutoff_exclusive'] for c in chunks for s in c['spans']),'Beyond allowed prefix')
        qpath=DEST/(qid+'.json')
        if qpath.exists():ensure(read(qpath)==chunks,'Previously interrupted output changed')
        else:write(qpath,chunks)
        query=query_text(q)
        vecs=embed_texts([c['text'] for c in chunks],mdl,tok)
        queryvec=embed_texts([query],mdl,tok)[0]
        sim=vecs@queryvec
        ensure(np.isfinite(sim).all(),'Nonfinite dense scores')
        ranked=sorted(range(len(chunks)),key=lambda j:(-float(sim[j]),j))[:50]
        dense.append((qid,query,ranked,[float(sim[j]) for j in ranked]))
        stage.append({'qid':qid,'chunks':len(chunks),'prefix_paragraphs':len(prefix),
                      'chunking_and_dense_seconds':time.perf_counter()-before})
        print('Dense',i,len(questions),'blocks',len(chunks),flush=True)
    dense_peak=torch.cuda.max_memory_allocated()
    del mdl
    gc.collect()
    torch.cuda.empty_cache()
    tok=AutoTokenizer.from_pretrained(ROOT/'models/reranker',local_files_only=True)
    mdl=AutoModelForSequenceClassification.from_pretrained(ROOT/'models/reranker',local_files_only=True,dtype=torch.float16).to('cuda').eval()
    torch.cuda.reset_peak_memory_stats()
    selection=[]
    rankings=[]
    for i,((qid,query,ranked,scores),tim) in enumerate(zip(dense,stage,strict=True),1):
        chunks=read(DEST/(qid+'.json'))
        rank={'qid':qid,'dense_top50':ranked,'dense_scores':scores}
        choices={'A':sorted(ranked[:5])}
        for name,k in [('B',10),('C',50)]:
            ids=ranked[:k]
            t=time.perf_counter()
            reranked=rerank_scores(query,[chunks[j]['text'] for j in ids],mdl,tok)
            tim[name+'_rerank_seconds']=time.perf_counter()-t
            ensure(np.isfinite(reranked).all(),'Nonfinite reranker scores')
            rank[name+'_scores']=reranked
            choices[name]=select(ids,reranked)
        rankings.append(rank)
        for name,ids in choices.items():
            ensure(len(set(ids))==min(5,len(chunks)),'Block count')
            selection.append({'qid':qid,'condition':name,'ids':ids,
                              'tokens':sum(chunks[j]['bge_tokens'] for j in ids)})
        if i%4==0:print('Rerank',i,len(questions),flush=True)
    save_rows(DEST/'selection.jsonl',selection)
    save_rows(DEST/'rankings.jsonl',rankings)
    timing={'start_to_finish_seconds':time.perf_counter()-start,'per_question':stage,
            'dense_peak_allocated_bytes':dense_peak,'rerank_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,
            'settings':'fp16 model weights, float32 normalized vectors and logits. Dense once per item. B and C timed separately, B before C.'}
    write(DEST/'timing.json',timing)
    names=['selection.jsonl','rankings.jsonl','timing.json']+[q+'.json' for q in g['ids']]
    write(DEST/'retrieval.lock.json',{'utc':utc(),'design_sha256':sha(SITE/'design.json'),
                                    'hashes':{n:sha(DEST/n) for n in names}})
    load_records(g)
    print({'questions':len(questions),'retrieval_outputs':len(selection),'seconds':timing['start_to_finish_seconds']})


if __name__=='__main__':main()
