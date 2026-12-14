"""Bounded, resumable DeepSeek requests with immutable inputs and an attempt-level audit."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
from pathlib import Path
import platform
import re
import ssl
from threading import Lock, Event
import time

from answer_api import sha, canonical_sha, read, rows, write, utc, append, exclusive, validate_ledger, totals
from detectiveqa import ROOT

HOST = 'api.deepseek.com'
PRICE = {'deepseek-flash': (.04, 2., 8.), 'deepseek-v4-pro': (.30, 9., 27.)}
PRICE_SOURCE = 'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/'
HARD_CAP = 800
CNY_CAP = 300
PER_CALL = 5
FROZEN = {'price_CNY_per_million_hit_miss_output':{k:list(v) for k,v in PRICE.items()},
          'price_source':PRICE_SOURCE,'price_checked_local_date':'2026-12-14',
          'advertised_aliases':{'deepseek-flash':'DeepSeek-V4.1-Flash-1214','deepseek-v4-pro':'DeepSeek-V4-Pro-0813'},
          'billing':'Peak token estimate only. No invoice. Missing usage retains 5 CNY conservative provision.',
          'project_attempt_limit':HARD_CAP,'project_cny_limit':CNY_CAP,
          'max_http_attempts_per_item':3,'response_repair':False,
          'retry':'Only connection loss, timeout, HTTP 408, 429 or 5xx. Never retry the content of a completed model answer.',
          'http_origin':'https://'+HOST,'redirects':False,'send_authorization_to_other_origins':False,
          'request_bytes_limit':180000,'max_concurrent':4}


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def hash_obj(x):
    return canonical_sha(x)


def save_rows(path, records):
    with path.open('x', encoding='utf8', newline='\n') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(',',':'))+'\n')


def rid_for(phase, source):
    return 'i'+hashlib.sha256((phase+':'+source).encode()).hexdigest()[:22]


def make_task(rid, system, data, model, max_tokens, meta):
    body = {'model':model,'temperature':0,'thinking':{'type':'disabled'},
            'max_tokens':max_tokens,'response_format':{'type':'json_object'},'stream':False,
            'messages':[{'role':'system','content':system},
                        {'role':'user','content':json.dumps(data,ensure_ascii=False,separators=(',',':'))}]}
    return {'id':rid,'meta':meta,'body':body,'body_sha256':hash_obj(body)}


def check_body(r, protocol):
    b=r['body']
    ensure(re.fullmatch(r'i[a-f0-9]{22}',r['id']) and hash_obj(b)==r['body_sha256'],'Bad request digest')
    ensure(b['model'] in PRICE and b['model']==protocol['model'],'Unexpected API model')
    ensure(type(b['max_tokens']) is int and 1<=b['max_tokens']<=1024,'Output limit')
    ms=b['messages']
    data=json.loads(ms[1]['content'])
    ensure(b==make_task(r['id'],protocol['system'],data,b['model'],protocol['max_tokens'],r['meta'])['body'],'Request configuration changed')
    ensure(len(json.dumps(b,ensure_ascii=False).encode())<=FROZEN['request_bytes_limit'],'Request exceeds byte cap')
    ensure(data.get('item_id')==r['id'],'Wrong item')
    forbidden={'gold','reference_reasoning','clue_positions','correctness','correct_answer','condition','human_note',
               'human_ratings','confirmed_by','score','exact_match','qid','gold_pids','operator','answer_position'}
    def check(v):
        if isinstance(v,dict):
            ensure(not forbidden.intersection(v),'Private metadata in prompt')
            for x in v.values(): check(x)
        if isinstance(v,list):
            for x in v: check(x)
    check(data)
    if protocol['role']=='answer':
        ensure(set(data)=={'item_id','question','options','evidence'},'Answer allowlist failed')
        ensure(r['meta']['condition'] in ('A','B','C','N','D'),'Wrong condition')
        ensure((not data['evidence'])==(r['meta']['condition']=='N'),'Empty evidence mismatch')
        if r['meta']['condition'] in 'ABC': ensure(1<=len(data['evidence'])<=5,'Block cap')
    elif protocol['role']=='review':
        ensure(set(data) in ({'item_id','question','options','evidence','response'},
                              {'item_id','question','options','evidence','response','initial_review'}),'Review allowlist failed')
        ensure(set(data['response'])=={'answer','abstain','brief_reason','citations'},'Reviewer disclosure')
    elif protocol['role']=='annotation':
        ensure(set(data)=={'item_id','question','options','evidence'},'Annotation allowlist failed')
    else: raise ValueError('Unknown role')


def freeze_batch(name,tasks,role,design,inputs):
    ensure(re.fullmatch(r'[a-z0-9_]+',name) and tasks,'Bad batch')
    out=ROOT/'runs'/name
    ensure(not out.exists(),'Batch path already exists')
    first=tasks[0]['body']
    p={'name':name,'role':role,'frozen_utc':utc(),'count':len(tasks),'model':first['model'],
       'system':first['messages'][0]['content'],'max_tokens':first['max_tokens'],
       'design':design,'settings':FROZEN,'runtime':{'python':platform.python_version(),'openssl':ssl.OPENSSL_VERSION},
       'source_hashes':{str(Path(x).resolve().relative_to(ROOT).as_posix()):sha(x) for x in inputs},
       'runner_hashes':{s:sha(ROOT/s) for s in ['src/study_transport.py','src/answer_api.py']}}
    ensure(len({r['id'] for r in tasks})==len(tasks),'Duplicate item ID')
    for r in tasks:check_body(r,p)
    out.mkdir()
    save_rows(out/'tasks.jsonl',tasks)
    p['tasks_sha256']=sha(out/'tasks.jsonl')
    write(out/'protocol.json',p)
    write(out/'inputs.lock.json',{'protocol_sha256':sha(out/'protocol.json'),'utc':utc()})
    print(json.dumps({'frozen':name,'items':len(tasks),'role':role,'model':p['model'],'calls':0}),flush=True)
    return out


def checked_batch(name, for_execution=False):
    ensure(re.fullmatch(r'[a-z0-9_]+',name),'Unsafe batch name')
    out=ROOT/'runs'/name
    p=read(out/'protocol.json')
    ensure(sha(out/'protocol.json')==read(out/'inputs.lock.json')['protocol_sha256'],'Changed protocol')
    ensure(name==p['name'] and sha(out/'tasks.jsonl')==p['tasks_sha256'],'Changed requests')
    ensure(p['settings']==FROZEN,'Unexpected budget/price/transport')
    if for_execution:
        ensure(p['runtime']=={'python':platform.python_version(),'openssl':ssl.OPENSSL_VERSION},'Runtime changed')
        for path,digest in (p['source_hashes']|p['runner_hashes']).items():
            ensure((ROOT/path).resolve().is_relative_to(ROOT) and sha(ROOT/path)==digest,'Source changed: '+path)
    tasks=rows(out/'tasks.jsonl')
    ensure(len(tasks)==len({r['id'] for r in tasks})==p['count'],'Incomplete batch')
    for r in tasks:check_body(r,p)
    return out,p,tasks


def price(model,usage):
    names=('prompt_tokens','prompt_cache_hit_tokens','prompt_cache_miss_tokens','completion_tokens')
    if not isinstance(usage,dict) or any(type(usage.get(k)) is not int or usage[k]<0 for k in names):return None
    a,b,c,d=(usage[k] for k in names)
    if b+c!=a:return None
    h,m,o=PRICE[model]
    return (h*b+m*c+o*d)/1e6


def connect():
    # No HTTP request (or token) is sent while establishing TLS.
    for i in range(10):
        con=http.client.HTTPSConnection(HOST,timeout=15,context=ssl.create_default_context())
        try:
            con.connect()
            con.sock.settimeout(160)
            return con
        except (OSError,http.client.HTTPException):
            con.close()
            if i==9:raise RuntimeError('Official API TLS unavailable before request')
            time.sleep(min(i+1,3)*.35)


def parse_http(status,raw,model):
    parsed=None
    errors=[]
    obj=raw if isinstance(raw,dict) else {}
    try:
        if status!=200:errors.append('http_failure')
        else:
            if not obj.get('model'):errors.append('missing_returned_model')
            if obj['choices'][0].get('finish_reason')!='stop':errors.append('finish_not_stop')
            parsed=json.loads(obj['choices'][0]['message']['content'])
            if not isinstance(parsed,dict):errors.append('non_object')
    except (ValueError,KeyError,IndexError,AttributeError,TypeError):
        errors.append('invalid_response_json')
    return {'http_status':status,'errors':errors,'parsed':parsed,'raw':raw,
            'model':obj.get('model'),'fingerprint':obj.get('system_fingerprint'),
            'usage':obj.get('usage'),'peak_cny':price(model,obj.get('usage'))}


def project_log():
    return ROOT/'budget/answer_api_ledger.jsonl'


def verify_phase(out,p,tasks):
    lock=read(out/'responses.lock.json')
    ensure(lock['protocol_sha256']==sha(out/'protocol.json'),'Output protocol mismatch')
    ensure(set(lock['final'])=={r['id'] for r in tasks},'Incomplete response lock')
    files={x.name for x in (out/'attempts').iterdir()}
    ensure(set(lock['attempts'])==files,'Unregistered attempt file')
    for n,h in lock['attempts'].items():
        ensure(re.fullmatch(r'i[a-f0-9]{22}_t[123]\.json',n) and sha(out/'attempts'/n)==h,'Modified response')
    result={}
    for t in tasks:
        name=lock['final'][t['id']]
        ensure(name in files and name.startswith(t['id']+'_'),'Output identity')
        record=read(out/'attempts'/name)
        ensure(record['id']==t['id'] and record['body_sha256']==t['body_sha256'],'Response binding')
        parsed=parse_http(record['http_status'],record['raw'],p['model'])
        ensure(all(record[k]==parsed[k] for k in parsed),'Raw/parsed response inconsistency')
        result[t['id']]=record
    return result


def locked(name):
    out,p,tasks=checked_batch(name)
    return out,p,tasks,verify_phase(out,p,tasks)


def execute(name,limit=None,workers=4,execute=False):
    out,p,tasks=checked_batch(name,True)
    ensure(1<=workers<=4,'Concurrency')
    if limit is not None:ensure(0<limit<=len(tasks),'Limit')
    if (out/'responses.lock.json').exists():
        verify_phase(out,p,tasks)
        return {'status':'already_locked','count':len(tasks)}
    if not execute:return {'status':'dry_run','count':len(tasks),'model':p['model']}
    key=(ROOT/'API.txt').read_text(encoding='utf-8-sig').strip()
    ensure(re.fullmatch(r'sk-[A-Za-z0-9_-]+',key),'Credential format')
    path=out/'attempts'
    protocol_sha=sha(out/'protocol.json')
    logpath=project_log()
    mutex=Lock()
    stop=Event()
    done={}
    attempts={}
    with exclusive(ROOT/'budget/answer_api.lock'):
        path.mkdir(exist_ok=True)
        log=rows(logpath)
        reserved, settled=validate_ledger(log)
        ensure(set(reserved)==set(settled),'Unresolved charge reservation in project ledger')
        byid={t['id']:t for t in tasks}
        for aid,e in reserved.items():
            if e['run_name']!=name:continue
            item=e['request_id']
            fn=item+'.json'
            uid=item.rsplit('_t',1)[0]
            ensure(uid in byid and e['request_sha256']==byid[uid]['body_sha256']
                   and e['protocol_sha256']==protocol_sha,'Different input in ledger')
            ensure(sha(path/fn)==settled[aid]['output_sha256'],'Modified or missing attempt')
            attempts[fn]=settled[aid]['output_sha256']
        ensure(set(attempts)=={x.name for x in path.iterdir()},'Unexpected attempt files')
        start_n,start_cap=totals(log)
        num=[start_n]
        cap=[start_cap]
        def work(t):
            uid=t['id']
            data=json.dumps(t['body'],ensure_ascii=False,separators=(',',':')).encode()
            for index in range(1,4):
                attempt=uid+'_t'+str(index)
                aid=name+':'+attempt
                fn=attempt+'.json'
                if fn in attempts:
                    record=read(path/fn)
                else:
                    if stop.is_set():return
                    con=connect()
                    with mutex:
                        if stop.is_set():con.close();return
                        if num[0]>=HARD_CAP or cap[0]+PER_CALL>CNY_CAP:
                            con.close();stop.set()
                            raise RuntimeError('Project attempt or budget limit')
                        append(logpath,{'event':'reserved','attempt_id':aid,'run_name':name,
                                        'request_id':attempt,'request_sha256':t['body_sha256'],'protocol_sha256':protocol_sha,
                                        'reserved_cny':PER_CALL,'reservation_is_actual_charge':False,'utc':utc()})
                        num[0]+=1
                        cap[0]+=PER_CALL
                    started=time.perf_counter()
                    start_utc=utc()
                    status=None
                    raw=None
                    non_json_body=None
                    try:
                        con.request('POST','/chat/completions',body=data,
                                    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json',
                                             'Connection':'close','Accept':'application/json'})
                        resp=con.getresponse()
                        status=resp.status
                        content=resp.read()
                        if key.encode() in content:
                            raise RuntimeError('Unexpected credential reflection; inspect reservation')
                        try:raw=json.loads(content)
                        except (ValueError,UnicodeError):
                            non_json_body=content.decode('utf8',errors='replace')
                    except (OSError,http.client.HTTPException):
                        status=None
                    finally:con.close()
                    record={'id':uid,'attempt':index,'body_sha256':t['body_sha256'],'started_utc':start_utc,
                            'elapsed_seconds':time.perf_counter()-started,'non_json_body':non_json_body,
                            **parse_http(status,raw,p['model'])}
                    write(path/fn,record)
                    digest=sha(path/fn)
                    amount=PER_CALL if record['peak_cny'] is None else record['peak_cny']
                    with mutex:
                        attempts[fn]=digest
                        append(logpath,{'event':'settled','attempt_id':aid,'utc':utc(),
                                        'upper_estimate_cny':amount,'unknown_usage_provision':record['peak_cny'] is None,
                                        'estimate_is_actual_bill':False,'output_sha256':digest})
                        cap[0]+=amount-PER_CALL
                    if status in (400,401,402,403,404) or (status==200 and record['peak_cny'] is None):
                        stop.set()
                        raise RuntimeError('Inspect HTTP status or missing usage before continuing')
                status=record['http_status']
                retryable=(status is None or status in (408,429) or 500<=status<600)
                if not retryable or index==3:
                    with mutex:
                        done[uid]=fn
                        if len(done)%10==0 or record['errors']:
                            print(json.dumps({'phase':name,'done':len(done),'status':status,'errors':record['errors'],
                                              'total_attempts':num[0]}),flush=True)
                    return
                if index<3:time.sleep(.8*index)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(work,t) for t in tasks[:limit]]
            try:
                for f in futures:f.result()
            except BaseException:
                stop.set()
                raise
        if len(done)==len(tasks):
            write(out/'responses.lock.json',{'protocol_sha256':protocol_sha,'utc':utc(),
                                             'attempts':dict(sorted(attempts.items())),'final':dict(sorted(done.items()))})
            verify_phase(out,p,tasks)
        return {'phase':name,'completed':len(done),'locked':len(done)==len(tasks),
                'total_attempts':num[0],'project_peak_plus_unknown_provisions':round(cap[0],8)}


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('batch')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--execute',action='store_true')
    opts=cli.parse_args()
    print(json.dumps(execute(opts.batch,opts.limit,opts.workers,opts.execute)))
