"""Forced-choice pilot, ordinary held-out questions and separately locked annotation condition."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from answer_diagnostic import validate_response
from study_transport import read,rows,sha,ensure,rid_for,make_task,freeze_batch,locked,write,hash_obj
from study_design import check_design,SITE,book_id,NAMES,PROMPT
from study_retrieve import formal_inputs,load_records,DEST
from retrieval import render_chunk

PILOT=ROOT/'runs/dev_retrieval_20261111_01'


def visible_blocks(q,chunks):
    source=read(ROOT/f'data/processed/books/{q["book_id"]}.json')
    by_id={x['pid']:x['text'] for x in source if x['pid']<q['cutoff_exclusive']}
    ensure(0<len(chunks)<=5 and [x['id'] for x in chunks]==sorted(set(x['id'] for x in chunks)),'Order or block count')
    blocks=[]
    for c in chunks:
        ensure(c['bge_tokens']<=512,'Chunk exceeds cap')
        fragments=[]
        for s in c['spans']:
            ensure(set(s)=={'pid','start','end'} and s['pid'] in by_id and
                   0<=s['start']<s['end']<=len(by_id[s['pid']]),'Evidence span outside allowed prefix')
            fragments.append({**s,'text':by_id[s['pid']][s['start']:s['end']]})
        ensure(render_chunk(c['spans'],by_id)==c['text'],'Evidence mismatch')
        blocks.append({'chunk_id':c['id'],'fragments':fragments})
    return blocks


def explicit_blocks(q,ids,tok,cap):
    by_id={x['pid']:x['text'] for x in read(ROOT/f'data/processed/books/{q["book_id"]}.json')
           if x['pid']<q['cutoff_exclusive']}
    ids=sorted(set(ids))
    ensure(ids and all(type(i) is int and i in by_id for i in ids),'Ineligible explicit paragraph')
    tokens=len(tok.encode('\n\n'.join(f'[{pid}]'+by_id[pid] for pid in ids),add_special_tokens=True))
    if tokens>cap:return None,tokens
    return [{'chunk_id':i,'fragments':[{'pid':p,'start':0,'end':len(by_id[p]),'text':by_id[p]}]}
            for i,p in enumerate(ids)],tokens


def question_task(name,q,condition,blocks,count):
    rid=rid_for(name,q['qid']+'_'+condition)
    data={'item_id':rid,'question':q['question'],'options':q['options'],'evidence':blocks}
    meta={'qid':q['qid'],'book':q['book_id'],'condition':condition,'bge_tokens':count}
    return make_task(rid,PROMPT,data,'deepseek-flash',512,meta)


def response_errors(task,record):
    data=json.loads(task['body']['messages'][1]['content'])
    r=record['parsed']
    errs=record['errors']+validate_response(r,data)
    if isinstance(r,dict) and r.get('abstain') is not False:errs.append('forced_choice_missing')
    return errs


def prepare(mode):
    name=NAMES[mode]
    deps=[Path(__file__),ROOT/'scripts/study_design.py',ROOT/'scripts/study_retrieve.py',
          ROOT/'src/answer_diagnostic.py',ROOT/'src/retrieval.py']
    tasks=[]
    over=[]
    if mode=='pilot':
        cfg=read(ROOT/'configs/protocol.json')
        split=read(ROOT/'configs/split.json')
        ip=ROOT/'data/processed/dev_inputs.jsonl'
        records=PILOT/'retrieval_records.jsonl'
        known=read(ROOT/'runs/api_development_20261116_01/protocol.json')['source_hashes']
        ensure(all(known[str(path.relative_to(ROOT))]==sha(path) for path in (records,ip)),'Development source changed')
        qs={q['qid']:q for q in rows(ip)}
        ensure(set(qs)==set(split['dev_ids']),'Nondevelopment pilot inputs')
        first=split['dev_ids'][:2]
        src={(r['qid'],r['condition']):r for r in rows(records)}
        for i in first:
            for c in 'ABCN':
                rec=src.get((i,c))
                blocks=[] if c=='N' else visible_blocks(qs[i],rec['evidence'])
                tasks.append(question_task(name,qs[i],c,blocks,0 if c=='N' else rec['total_bge_tokens']))
        deps.extend([ip,records,ROOT/'configs/split.json',ROOT/'configs/protocol.json'])
    else:
        d,g=check_design()
        cfg=d['model_settings']
        qs=formal_inputs(g)
        selected=load_records(g)
        deps.extend([SITE/'design.json',SITE/'design.lock.json',SITE/'screen.json',DEST/'retrieval.lock.json',
                     ROOT/'data/restricted/test_inputs.jsonl'])
        if mode=='ordinary':
            for i,q in qs.items():
                chunks=read(DEST/(i+'.json'))
                for c in 'ABCN':
                    record=selected.get((i,c))
                    blocks=[] if c=='N' else visible_blocks(q,[chunks[j] for j in record['ids']])
                    tasks.append(question_task(name,q,c,blocks,0 if c=='N' else record['tokens']))
        else:
            normal,_,ordinary,outs=locked(NAMES['ordinary'])
            ensure(len(outs)==len(g['ids'])*4 and {r['meta']['qid'] for r in ordinary}==set(g['ids']),'Normal replies not locked')
            deps.append(normal/'responses.lock.json')
    if mode in ('pilot','evidence'):
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(ROOT/'models/embedding',local_files_only=True)
        gold=ROOT/('data/restricted/dev_gold.jsonl' if mode=='pilot' else 'data/restricted/test_gold.jsonl')
        # This diagnostic intentionally extracts explicit indices. Never inject a label or reasoning.
        explicit={r['qid']:r['gold_pids'] for r in rows(gold) if r['qid'] in qs}
        ensure(set(explicit)==set(qs),'Missing explicit evidence')
        deps.append(gold)
        for i,q in qs.items():
            blocks,count=explicit_blocks(q,explicit[i],tok,cfg['gold_max_bge_tokens'])
            if blocks is None:over.append({'qid':i,'tokens':count,'reason':'over_16000_BGE_tokens'})
            else:tasks.append(question_task(name,q,'D',blocks,count))
    tasks.sort(key=lambda x:x['id'])
    design={'mode':mode,'forced_choice':True,'unknown_or_invalid_scored_incorrect':True,
            'D_overflow':over,'D_diagnostic_only':True,'ordinary_no_answer_or_reference_reasoning':True,
            'evidence_limit':'ABC five source-ordered blocks, N none, D complete annotated explicit paragraphs up to 16000 BGE tokens',
            'pilot_coverage':'First two original development IDs across ABCN plus all 20 development questions for D.' if mode=='pilot' else None}
    freeze_batch(name,tasks,'answer',design,deps)


if __name__=='__main__':
    ensure(sys.argv[1] in NAMES,'Unknown phase')
    prepare(sys.argv[1])
