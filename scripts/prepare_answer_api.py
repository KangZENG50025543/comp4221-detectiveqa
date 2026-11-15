"""Freeze development-only API inputs. No model calls, key reads or gold parsing."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from detectiveqa import read_json,read_jsonl,write_json,write_jsonl
from prepare_answer_diagnostic import INSTRUCTION,sha
from retrieval import render_chunk

def canonical_hash(body):
    return hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode('utf8')).hexdigest()

SYSTEM=INSTRUCTION+'''\nJSON format example only (not an answer to the task):
{"item_id":"COPY_THE_SUPPLIED_ID","answer":null,"abstain":true,"evidence_sufficient":"no","citations":[],"brief_reason":"Insufficient evidence."}'''

def main(run_name):
    out=ROOT/'runs'/run_name
    if out.exists():raise FileExistsError('Prepared batches are immutable; choose a new run name')
    cross=ROOT/'runs/cross_dataset_dev_20261111_01'
    prior=ROOT/'runs/answer_diagnostic_dev_20261111_01'
    old_protocol=read_json(prior/'protocol.json')
    if sha(prior/'protocol.json')!=read_json(prior/'input.lock.json')['protocol_sha256']:
        raise ValueError('Original diagnostic protocol changed')
    for name,h in old_protocol['input_hashes'].items():
        if sha(ROOT/name)!=h:raise ValueError('Source changed: '+name)
    paths=[ROOT/'runs/dev_retrieval_20261111_01/retrieval_records.jsonl',cross/'retrieval/retrieval_records.jsonl']
    records={}
    for path in paths:
        for rec in read_jsonl(path):
            k=(rec['qid'],rec['condition'])
            if k in records:raise ValueError('Duplicate retrieved record')
            records[k]=rec
    devpath=ROOT/'data/processed/dev_inputs.jsonl';extrapath=cross/'prepared/inputs.jsonl'
    dev={r['qid']:r for r in read_jsonl(devpath)};extra={r['qid']:r for r in read_jsonl(extrapath)}
    splitpath=ROOT/'configs/split.json';split=read_json(splitpath)
    qids=set(qid for qid,c in records)
    if len(qids)!=56 or any({c for q,c in records if q==qid}!=set('ABC') for qid in qids):
        raise ValueError('Expected original 56 development cases with A/B/C')
    review=read_json(cross/'human_review/manifest.json')
    # First of the four previously hash-selected review cases per dataset; no outcome filtering.
    smoke=[]
    for dataset in ('detectiveqa','musique','quality'):
        smoke.append(next(c['qid'] for c in review['cases'] if c['dataset']==dataset))
    def rank(qid):return hashlib.sha256(('api-dev-20261116:'+qid).encode()).hexdigest()
    order=smoke+sorted(qids-set(smoke),key=rank)
    requests,items,metadata=[],[],[]
    sources=paths+[devpath,extrapath,splitpath,cross/'human_review/manifest.json',prior/'protocol.json',prior/'input.lock.json',Path(__file__),ROOT/'scripts/prepare_answer_diagnostic.py',ROOT/'src/retrieval.py']
    for qid in order:
        if qid in dev:
            q=dev[qid];dataset='detectiveqa';group=q['book_id']
            if qid not in split['dev_ids']:raise ValueError('Heldout question blocked')
            source=ROOT/f'data/processed/books/{group}.json';sources.append(source)
            paras=[p for p in read_json(source) if p['pid']<q['cutoff_exclusive']]
        else:
            q=extra[qid];dataset=q['dataset'];group=q['group_id']
            if q['source_split']!='dev':raise ValueError('Non-development supplemental input')
            paras=q['paragraphs']
        by_pid={p['pid']:p['text'] for p in paras}
        conditions=sorted('ABCN',key=lambda c:rank(qid+':'+c))
        for condition in conditions:
            rid='dev_'+hashlib.sha256((qid+':'+condition).encode()).hexdigest()[:20]
            chunks=[]
            if condition!='N':
                rec=records[qid,condition]
                if rec['question']!=q['question'] or rec['options']!=q['options']:raise ValueError('Question mismatch')
                for c in rec['evidence']:
                    fs=[]
                    for s in c['spans']:
                        if s['pid'] not in by_pid or not 0<=s['start']<s['end']<=len(by_pid[s['pid']]):raise ValueError('Evidence beyond allowed input')
                        fs.append({**s,'text':by_pid[s['pid']][s['start']:s['end']]})
                    if render_chunk(c['spans'],by_pid)!=c['text']:raise ValueError('Evidence text mismatch')
                    chunks.append({'chunk_id':c['id'],'fragments':fs})
            item={'item_id':rid,'question':q['question'],'options':q['options'],'evidence':chunks}
            body={'model':'deepseek-flash','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(item,ensure_ascii=False)}],
                'thinking':{'type':'disabled'},'temperature':0,'max_tokens':512,'response_format':{'type':'json_object'},'stream':False}
            phase='smoke' if qid in smoke else 'development'
            requests.append({'request_id':rid,'qid':qid,'dataset':dataset,'condition':condition,'phase':phase,'body':body,'request_sha256':canonical_hash(body)})
            items.append({'request_id':rid,'item':item})
            metadata.append({'request_id':rid,'qid':qid,'dataset':dataset,'group_id':group,'condition':condition,'phase':phase,
                'selected_chunks':len(chunks),'source_bge_tokens':0 if condition=='N' else rec['total_bge_tokens'],
                'request_utf8_bytes':len(json.dumps(body,ensure_ascii=False).encode('utf8'))})
    if len(requests)!=224 or len({x['request_id'] for x in requests})!=224:raise ValueError('Unexpected request count')
    out.mkdir(parents=True)
    write_jsonl(out/'requests.jsonl',requests);write_jsonl(out/'items.jsonl',items)
    write_json(out/'request_manifest.json',{'requests':metadata,'smoke_selection':'First existing hash-selected human-review question per dataset; every A/B/C/N condition retained','smoke_question_ids':smoke})
    pricing={'currency':'CNY','input_cache_hit_per_million':0.04,'input_cache_miss_per_million':2,'output_per_million':8,
        'verified_date':'2026-11-16','source_url':'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/',
        'advertised_version':'DeepSeek-V4.1-Flash-1017','cost_policy':'Use peak rates as an upper estimate from returned usage; actual account bill not inferred. Off-peak rates are lower.'}
    gold_paths=[ROOT/'data/restricted/dev_gold.jsonl',cross/'prepared/gold.jsonl']
    protocol={'prepared_utc':datetime.now(timezone.utc).isoformat(),'status':'development_api_pilot_frozen','provider':'deepseek',
        'base_url':'https://api.deepseek.com','model':'deepseek-flash','source_split':'dev','max_attempts':800,
        'project_budget_cny':300,'pilot_budget_cny':10,'reserve_cny_per_attempt':5,'max_tokens':512,'pricing':pricing,
        'questions':56,'requests':224,'smoke_request_ids':[r['request_id'] for r in requests if r['phase']=='smoke'],
        'phases':{'smoke':{'questions':3,'requests':12},'development':{'questions':53,'requests':212}},
        'conditions':{'A':'Original dense top5','B':'Original min(10,N) rerank top5','C':'Original min(50,N) rerank top5','N':'No context; same question/options/prompt'},
        'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in dict.fromkeys(sources)},
        'gold_hashes':{str(p.relative_to(ROOT)):sha(p) for p in gold_paths},
        'prepared_hashes':{name:sha(out/name) for name in ('requests.jsonl','items.jsonl','request_manifest.json')},
        'decoding':{'temperature':0,'thinking':'disabled','max_tokens':512,'response_format':'json_object','stream':False},
        'reported_backend_revision':None,'reported_system_fingerprint':None,'seed':None,
        'answer_policy':'Abstention permitted, counted incorrect in full-denominator scoring; report coverage separately. This development pilot extends the earlier agent diagnostic and differs from the submitted forced-choice wording; final evaluation policy remains unfrozen.',
        'budget_reservation_explanation':'5 CNY is a conservative budget reservation, not estimated or actual spending. With the documented 1M context and 512 output limit, peak token prices yield a smaller token-only maximum; reservation covers uncertainty and is retained if usage is missing.',
        'failures':'One attempt per request; no automatic semantic repair or retries. Preserve failures and original request count.',
        'gold_policy':'Byte hashes only before execution. Scoring must occur after response locks; reference labels never enter prompts.',
        'known_quality_flags':'Retain every existing development case. Human question flags and AI audits are diagnostic annotations, not post-result removal criteria.',
        'formal_protocol_modified':False,'heldout_evaluation_enabled':False,'paid_requests_sent_by_preparation':0,
        'limitations':['Provider model alias is not an immutable checkpoint. Save actual returned model/fingerprint; report changes.',
            'Temperature 0 does not prove deterministic backend behavior.',
            'Earlier development exposure persists; this is not independent heldout validation.',
            'BGE source token counts and UTF-8 byte counts are not billed model tokens.']}
    write_json(out/'protocol.json',protocol)
    write_json(out/'input.lock.json',{'locked_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha(out/'protocol.json')})
    print(json.dumps({'run':str(out),'requests_prepared':len(requests),'smoke_requests':12,'requests_sent':0,'gold_parsed':False},ensure_ascii=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run-name',default='api_development_20261116_01');args=ap.parse_args()
    if Path(args.run_name).name!=args.run_name or args.run_name in {'.','..'}:raise ValueError('Invalid run name')
    main(args.run_name)
