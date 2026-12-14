"""Recompute retrieval and the five series of request digests. Never sends a request."""
from collections import defaultdict
import gc
import json
from pathlib import Path
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_transport import read, rows, ensure, hash_obj, sha
from study_design import NAMES, book_id
from study_retrieve import select, formal_inputs
from study_answer import question_task, visible_blocks, explicit_blocks
from detectiveqa import query_text, prefix_for_question, evidence_coverage
from retrieval import make_chunks, embed_texts, rerank_scores

CONFIG=ROOT/'configs/reproduction_20261214.json'


def source_inputs(target):
    cfg=read(ROOT/'configs/protocol.json')
    split=read(ROOT/'configs/split.json')
    for k,v in target['settings'].items():
        ensure(cfg[k]==v, 'Setting mismatch '+k)
    ensure(cfg['dataset_revision']==target['dataset_revision'],'Different dataset')
    seen=set(target['excluded_exposed_books'])
    if (ROOT/'scout/exposure_registry.json').exists():
        old=read(ROOT/'scout/exposure_registry.json')['previous_detectiveqa_test_exposure']
        ensure(set(old['book_ids'])==seen,'Different historical exposure')
    ids=[i for i in split['test_ids'] if book_id(i) not in seen]
    books=[b for b in split['test_books'] if b not in seen]
    ensure(not set(books)&set(split['dev_books']) and hash_obj(ids)==target['ids_sha256'],'Different population')
    qs=formal_inputs({'ids':ids,'books':books})
    ensure(hash_obj(qs)==target['input_sha256'],'Different questions')
    for b in books:
        ensure(hash_obj(read(ROOT/'data/processed/books'/f'{b}.json'))==target['books_sha256'][str(b)],'Different novel content')
    return cfg,qs


def check_coverage(target, calculated):
    for k,r in calculated.items():
        expected=target['coverage'][k]
        ensure(abs(statistics.fmean(r)-expected['full_paragraph_recall'])<1e-12 and
               abs(sum(x==1 for x in r)/len(r)-expected['all_explicit_evidence_covered'])<1e-12,
               'Different coverage for '+k)
        print(k,'mean recall',round(statistics.fmean(r),6),'complete',sum(x==1 for x in r))


def main():
    target=read(CONFIG)
    cfg,qs=source_inputs(target)
    if sys.argv[1:]==['--inputs-only']:
        print('Verified processed books and ordinary questions for',len(qs),'items. No model loaded.')
        return
    ensure(not sys.argv[1:],'Use --inputs-only, or no options to recompute on GPU.')
    for name,h in target['assets_sha256'].items():
        ensure(sha(ROOT/name)==h,'Different model asset '+name)
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer,AutoModelForSequenceClassification
    ensure(torch.cuda.is_available(),'A CUDA GPU is required for this replication path')
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.set_num_threads(4)
    encoder=ROOT/'models/embedding'
    reranker=ROOT/'models/reranker'
    tok=AutoTokenizer.from_pretrained(encoder,local_files_only=True)
    model=AutoModel.from_pretrained(encoder,local_files_only=True,dtype=torch.float16).to('cuda').eval()
    candidates={}
    for j,(qid,q) in enumerate(qs.items(),1):
        prefix=prefix_for_question(read(ROOT/f"data/processed/books/{q['book_id']}.json"),q['cutoff_exclusive'])
        chunks=make_chunks(prefix,tok,cfg['chunk_max_tokens'])
        vec=embed_texts([chunk['text'] for chunk in chunks],model,tok)
        query=query_text(q)
        sims=vec@embed_texts([query],model,tok)[0]
        indices=sorted(range(len(chunks)),key=lambda x:(-float(sims[x]),x))[:50]
        candidates[qid]=(chunks,query,indices)
        if j%10==0:print('Encoded',j,flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    pairtok=AutoTokenizer.from_pretrained(reranker,local_files_only=True)
    ranker=AutoModelForSequenceClassification.from_pretrained(reranker,local_files_only=True,dtype=torch.float16).to('cuda').eval()
    selections={}
    body_hashes={}
    for qid,q in qs.items():
        chunks,query,ranked=candidates[qid]
        selected={'pool10':ranked[:10],'pool50':ranked,'A':sorted(ranked[:5]),'N':[]}
        for k,m in [(10,'B'),(50,'C')]:
            ids=ranked[:k]
            selected[m]=select(ids,rerank_scores(query,[chunks[x]['text'] for x in ids],ranker,pairtok))
        for m in 'ABCN':
            blocks=[chunks[x] for x in selected[m]]
            task=question_task(NAMES['ordinary'],q,m,visible_blocks(q,blocks) if blocks else [],sum(x['bge_tokens'] for x in blocks))
            body_hashes[task['id']]=task['body_sha256']
        selections[qid]=selected
    # Check all ordinary contents against the original batch before parsing the reference file.
    ensure(hash_obj(body_hashes)==target['ordinary_bodies_sha256'],
           'Generated requests differ. Check hardware, pinned libraries and ranking boundaries. Do not tune to match.')
    print('Verified identical ordinary request bodies:',len(body_hashes),flush=True)
    explicit={q['qid']:q['gold_pids'] for q in rows(ROOT/'data/restricted/test_gold.jsonl') if q['qid'] in qs}
    measures=defaultdict(list)
    d_hashes={}
    for key,q in qs.items():
        chunks,_,_=candidates[key]
        src=read(ROOT/f"data/processed/books/{q['book_id']}.json")
        for method,ids in selections[key].items():
            if method!='N':
                measures[method].append(evidence_coverage([chunks[i] for i in ids],explicit[key],src)['full_paragraph_recall'])
        blocks,count=explicit_blocks(q,explicit[key],tok,cfg['gold_max_bge_tokens'])
        ensure(blocks is not None,'New overlength item')
        task=question_task(NAMES['evidence'],q,'D',blocks,count)
        d_hashes[task['id']]=task['body_sha256']
    ensure(hash_obj(d_hashes)==target['explicit_bodies_sha256'],'D digest changed')
    check_coverage(target,measures)
    print('Verified',len(d_hashes),'explicit request bodies. No API calls.')


if __name__=='__main__':
    main()
