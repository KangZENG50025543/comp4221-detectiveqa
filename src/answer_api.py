"""Frozen DeepSeek development runner. No gold access; network is opt-in."""
import hashlib
import json
import math
import platform
import os
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import requests
from answer_diagnostic import validate_response

URL = 'https://api.deepseek.com/chat/completions'
RESERVE = 5.0

def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]

def write(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())

def append(path, value):
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')
        f.flush()
        os.fsync(f.fileno())

def utc():
    return datetime.now(timezone.utc).isoformat()

@contextmanager
def exclusive(path):
    # Never remove somebody else's lock, including after a crashed process.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.fsync(fd)
        yield
    finally:
        os.close(fd)
        Path(path).unlink()

def under(base, name):
    target = (base / name).resolve()
    if not target.is_relative_to(base.resolve()):
        raise ValueError('Path escapes frozen root')
    return target

def checked(root, run_name):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_name):
        raise ValueError('Invalid run name')
    run = root / 'runs' / run_name
    p = read(run / 'protocol.json')
    if sha(run / 'protocol.json') != read(run / 'input.lock.json')['protocol_sha256']:
        raise ValueError('Protocol hash mismatch')
    fixed = {'status':'development_api_pilot_frozen', 'provider':'deepseek', 'base_url':'https://api.deepseek.com', 'model':'deepseek-flash', 'source_split':'dev', 'max_attempts':800, 'project_budget_cny':300, 'pilot_budget_cny':10, 'reserve_cny_per_attempt':5, 'max_tokens':512}
    if any(p.get(k) != v for k,v in fixed.items()):
        raise ValueError('Unsupported protocol')
    price = p['pricing']
    if any(price.get(k) != v for k,v in {'currency':'CNY', 'input_cache_hit_per_million':0.04,'input_cache_miss_per_million':2,'output_per_million':8}.items()):
        raise ValueError('Unsupported pricing')
    for section, base in [('prepared_hashes',run), ('source_hashes',root)]:
        for name, expected in p[section].items():
            # Do not permit source metadata to smuggle gold reads.
            if 'gold' in name.lower() or 'restricted' in Path(name).parts or 'test' in Path(name).name.lower() or (base == root and name in p.get('gold_hashes', {})):
                raise ValueError('Forbidden source path')
            if sha(under(base,name)) != expected:
                raise ValueError('Frozen source hash mismatch')
    if not {'requests.jsonl','items.jsonl'}.issubset(p['prepared_hashes']):
        raise ValueError('Prepared file set mismatch')
    if any(not isinstance(h,str) or not re.fullmatch(r'[0-9a-f]{64}',h) for h in p['gold_hashes'].values()):
        raise ValueError('Invalid gold hash metadata')
    req = rows(run / 'requests.jsonl')
    items = rows(run / 'items.jsonl')
    ids = [r['request_id'] for r in req]
    if len(ids) != len(set(ids)) or set(ids) != {i['request_id'] for i in items} or len(items) != len(req):
        raise ValueError('Request identity mismatch')
    itemmap = {i['request_id']:i['item'] for i in items}
    source_names = {str(Path(n)).replace('\\','/'): n for n in p['source_hashes']}
    required = ['data/processed/dev_inputs.jsonl','runs/cross_dataset_dev_20261111_01/prepared/inputs.jsonl','configs/split.json']
    if not set(required).issubset(source_names):
        raise ValueError('Missing frozen development sources')
    dev_ids = set(read(root / required[2])['dev_ids'])
    originals = {}
    for row in rows(root / required[0]):
        if row['qid'] in dev_ids:
            originals[('detectiveqa',row['qid'])] = row
    for row in rows(root / required[1]):
        if row['source_split'] != 'dev' or row['dataset'] not in ('musique','quality'):
            raise ValueError('Cross source is not development')
        originals[(row['dataset'],row['qid'])] = row
    for r in req:
        rid = r['request_id']
        if r.get('dataset') not in ('detectiveqa','musique','quality') or r.get('condition') not in ('A','B','C','N'):
            raise ValueError('Invalid dataset or condition')
        original = originals.get((r['dataset'],r['qid']))
        if original is None or any(itemmap[rid].get(k) != original.get(k) for k in ('question','options')):
            raise ValueError('Question is not frozen development input')
        if not isinstance(rid,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',rid) or r['phase'] not in ('smoke','development'):
            raise ValueError('Unsafe request identity')
        b = r['body']
        if set(b) != {'model','messages','temperature','thinking','max_tokens','response_format','stream'}:
            raise ValueError('Body allowlist mismatch')
        if any(b.get(k) != v for k,v in {'model':'deepseek-flash','temperature':0,'thinking':{'type':'disabled'},'max_tokens':512,'response_format':{'type':'json_object'},'stream':False}.items()):
            raise ValueError('Body settings mismatch')
        if not isinstance(b['messages'],list) or not b['messages'] or any(set(m) != {'role','content'} or m['role'] not in ('system','user') or not isinstance(m['content'],str) for m in b['messages']):
            raise ValueError('Invalid messages')
        if r['request_sha256'] != canonical_sha(b):
            raise ValueError('Request hash mismatch')
        if itemmap[rid].get('item_id') != rid:
            raise ValueError('Item identity mismatch')
        if [m['role'] for m in b['messages']] != ['system','user'] or json.loads(b['messages'][1]['content']) != itemmap[rid]:
            raise ValueError('Prompt item mismatch')
    if set(p['smoke_request_ids']) != {r['request_id'] for r in req if r['phase']=='smoke'}:
        raise ValueError('Smoke identity mismatch')
    return run,p,req,itemmap

def usage_cost(usage):
    fields = ['prompt_tokens','prompt_cache_hit_tokens','prompt_cache_miss_tokens','completion_tokens']
    if not isinstance(usage,dict) or any(type(usage.get(k)) is not int or usage[k] < 0 for k in fields):
        raise ValueError('Missing or invalid usage')
    if usage['prompt_cache_hit_tokens'] + usage['prompt_cache_miss_tokens'] != usage['prompt_tokens']:
        raise ValueError('Inconsistent usage')
    return (usage['prompt_cache_hit_tokens']*.04 + usage['prompt_cache_miss_tokens']*2 + usage['completion_tokens']*8)/1_000_000

def validate_ledger(log):
    reserved, settled = {}, {}
    for e in log:
        if not isinstance(e,dict) or e.get('event') not in ('reserved','settled'):
            raise ValueError('Invalid ledger event')
        aid=e.get('attempt_id')
        if not isinstance(aid,str) or not aid:
            raise ValueError('Invalid attempt identity')
        if e['event']=='reserved':
            if aid in reserved or e.get('reserved_cny') != 5 or e.get('reservation_is_actual_charge') is not False:
                raise ValueError('Invalid or duplicate reservation')
            if not all(isinstance(e.get(k),str) and re.fullmatch(r'[A-Za-z0-9_-]+',e[k]) for k in ('run_name','request_id')) or aid != e['run_name']+':'+e['request_id']:
                raise ValueError('Invalid ledger reference')
            if any(not isinstance(e.get(k),str) or not re.fullmatch(r'[0-9a-f]{64}',e[k]) for k in ('request_sha256','protocol_sha256')):
                raise ValueError('Invalid ledger hash')
            reserved[aid]=e
        else:
            value=e.get('upper_estimate_cny')
            if aid not in reserved or aid in settled or type(value) not in (int,float) or not math.isfinite(value) or value<0 or e.get('estimate_is_actual_bill') is not False:
                raise ValueError('Invalid or duplicate settlement')
            if not isinstance(e.get('output_sha256'),str) or not re.fullmatch(r'[0-9a-f]{64}',e['output_sha256']):
                raise ValueError('Invalid settlement hash')
            settled[aid]=e
    return reserved,settled

def totals(log, run_name=None):
    reserved,settled=validate_ledger(log)
    selected={a:e for a,e in reserved.items() if run_name is None or e['run_name']==run_name}
    return len(selected), sum(settled[a]['upper_estimate_cny'] if a in settled else RESERVE for a in selected)

def execution_identity(root, protocol_hash):
    return {'protocol_sha256':protocol_hash,'code_hashes':{name:sha(root/name) for name in ('src/answer_api.py','scripts/run_answer_api.py','src/answer_diagnostic.py')},'python_version':platform.python_version(),'requests_version':requests.__version__}

def run_api(root, run_name, phase='smoke', execute=False, post=None):
    if phase not in ('smoke','development'):
        raise ValueError('Invalid phase')
    root = Path(root)
    run,p,req,items = checked(root,run_name)
    selected = [r for r in req if r['phase']==phase]
    budget = root / 'budget'
    ledger = budget / 'answer_api_ledger.jsonl'
    log = rows(ledger) if ledger.exists() else []
    count,cost = totals(log)
    summary = {'phase':phase,'selected_count':len(selected),'tracked_attempts':count,'tracked_upper_estimate_plus_unknown_reservations_cny':cost,'execute':execute}
    # Dry runs inspect existing outputs too, without creating state or reading credentials.
    existing = run / 'outputs'
    registered = {e.get('request_id'):e for e in log if e.get('event')=='reserved' and e.get('run_name')==run_name}
    settled = {e['attempt_id']:e for e in log if e.get('event')=='settled'}
    if existing.exists():
        for path in existing.iterdir():
            reservation = registered.get(path.stem)
            settlement = settled.get(reservation['attempt_id']) if reservation else None
            if not path.is_file() or path.suffix != '.json' or not reservation:
                raise ValueError('Unregistered output')
            if settlement and sha(path) != settlement['output_sha256']:
                raise ValueError('Altered output')
    if not execute:
        return summary
    key = os.environ.get('DEEPSEEK_API_KEY')
    if not key:
        raise ValueError('DEEPSEEK_API_KEY is required')
    budget.mkdir(exist_ok=True)
    with exclusive(budget / 'answer_api.lock'):
        # Recheck immutable inputs and ledger after acquiring project-wide lock.
        run,p,req,items = checked(root,run_name)
        log = rows(ledger) if ledger.exists() else []
        validate_ledger(log)
        identity=execution_identity(root,sha(run/'protocol.json'))
        execution_lock=run/'execution.lock.json'
        if execution_lock.exists():
            if read(execution_lock) != identity:
                raise ValueError('Execution code or runtime changed')
        else:
            if any(e.get('run_name')==run_name for e in log):
                raise ValueError('Existing attempts lack execution identity')
            write(execution_lock,identity)
        outputs = run / 'outputs'
        outputs.mkdir(exist_ok=True)
        expected_paths = {r['request_id']+'.json' for r in req}
        if any(x.name not in expected_paths for x in outputs.iterdir()):
            raise ValueError('Unexpected output file')
        if phase=='development':
            smoke = read(run / 'smoke.responses.lock.json')
            if not smoke.get('compatibility_passed') or smoke['protocol_sha256'] != sha(run/'protocol.json'):
                raise ValueError('Smoke compatibility has not passed')
            for name,digest in smoke['output_hashes'].items():
                if sha(under(outputs,name)) != digest:
                    raise ValueError('Smoke output changed')
        for r in selected:
            rid = r['request_id']
            attempt = run_name + ':' + rid
            prior = [e for e in log if e.get('attempt_id')==attempt]
            dest = outputs/(rid+'.json')
            if prior:
                if any(e['event']=='reserved' and (e.get('request_sha256') != r['request_sha256'] or e.get('protocol_sha256') != sha(run/'protocol.json')) for e in prior):
                    raise ValueError('Prior attempt belongs to different frozen input')
                settled = [e for e in prior if e['event']=='settled']
                if not settled or not dest.exists() or sha(dest) != settled[-1]['output_sha256']:
                    raise ValueError('Unresolved or altered prior attempt; manual audit required')
                if read(dest)['errors']:
                    raise ValueError('Prior compatibility failure; expansion stopped')
                continue
            if dest.exists():
                raise ValueError('Unregistered output; refusing overwrite')
            reserved_ids = {e['attempt_id'] for e in log if e['event']=='reserved'}
            settled_ids = {e['attempt_id'] for e in log if e['event']=='settled'}
            if reserved_ids - settled_ids:
                raise ValueError('Project has unresolved reservation; manual audit required')
            n,c = totals(log)
            _,pilot = totals(log,run_name)
            if n>=800 or c+RESERVE>300 or pilot+RESERVE>10:
                raise ValueError('Conservative budget/attempt limit reached')
            reservation = {'event':'reserved','attempt_id':attempt,'run_name':run_name,'request_id':rid,'request_sha256':r['request_sha256'],'protocol_sha256':sha(run/'protocol.json'),'reserved_cny':RESERVE,'reservation_is_actual_charge':False,'utc':utc()}
            append(ledger,reservation)
            log.append(reservation)
            started=time.perf_counter()
            result={'request_id':rid,'request_sha256':r['request_sha256'],'response_model':None,'system_fingerprint':None,'usage':None,'upper_estimate_cny':None,'errors':[],'raw_http_json':None,'http_status':None,'parsed_response':None}
            known=False
            try:
                response=(post or requests.post)(URL,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},json=r['body'],timeout=(15,120),allow_redirects=False)
                result['http_status']=response.status_code
                try:
                    raw=response.json()
                    result['raw_http_json']=raw
                except ValueError:
                    raise ValueError('Non-JSON HTTP response')
                if response.status_code != 200:
                    raise ValueError('HTTP error')
                if not isinstance(raw,dict):
                    raise ValueError('Invalid HTTP JSON object')
                result.update(response_model=raw.get('model'),system_fingerprint=raw.get('system_fingerprint'),usage=raw.get('usage'))
                if not isinstance(raw.get('model'),str) or not raw['model'].strip():
                    result['errors'].append('Missing response model')
                for previous in outputs.glob('*.json'):
                    earlier=read(previous)
                    if earlier.get('response_model') != result['response_model']:
                        result['errors'].append('Response model changed')
                    if earlier.get('system_fingerprint') != result['system_fingerprint']:
                        result['errors'].append('Response fingerprint changed')
                result['system_fingerprint_reported']=result['system_fingerprint'] is not None
                result['upper_estimate_cny']=usage_cost(raw.get('usage'))
                known=True
                choice=raw['choices'][0]
                if choice.get('finish_reason')!='stop':
                    result['errors'].append('Non-stop finish reason')
                content=choice['message']['content']
                result['parsed_response']=json.loads(content)
                result['errors'].extend(validate_response(result['parsed_response'],items[rid]))
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
                # Exception text may contain remote text or credentials: never log it.
                result['errors'].append('Request, usage, or response validation failure')
            finally:
                result['elapsed_seconds']=time.perf_counter()-started
                write(dest,result)
            if known:
                event={'event':'settled','attempt_id':attempt,'utc':utc(),'upper_estimate_cny':result['upper_estimate_cny'],'estimate_is_actual_bill':False,'output_sha256':sha(dest)}
                append(ledger,event)
                log.append(event)
            if result['errors']:
                raise ValueError('Attempt failed; audit output before any continuation')
        hashes={r['request_id']+'.json':sha(outputs/(r['request_id']+'.json')) for r in selected}
        lock={'phase':phase,'protocol_sha256':sha(run/'protocol.json'),'output_hashes':hashes,'compatibility_passed':True,'utc':utc()}
        lockpath=run/(phase+'.responses.lock.json')
        if lockpath.exists():
            old=read(lockpath)
            if old['output_hashes']!=hashes or old['protocol_sha256']!=lock['protocol_sha256']:
                raise ValueError('Response lock mismatch')
        else:
            write(lockpath,lock)
        allfiles={r['request_id']+'.json' for r in req}
        if allfiles == {x.name for x in outputs.iterdir()} and all(not read(outputs/n)['errors'] for n in allfiles):
            if not (run/'responses.lock.json').exists():
                write(run/'responses.lock.json',{'protocol_sha256':sha(run/'protocol.json'),'output_hashes':{n:sha(outputs/n) for n in sorted(allfiles)},'utc':utc()})
        count,cost=totals(log)
        summary.update(tracked_attempts=count,tracked_upper_estimate_plus_unknown_reservations_cny=cost,completed_count=len(selected))
        return summary
