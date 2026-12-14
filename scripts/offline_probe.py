"""Local immutable input/output helpers for development-only probes."""
from pathlib import Path
import hashlib
import os
import subprocess
import time
from prepare_local_reader import EXE,MODEL,BIN,runtime_hashes
from study_transport import ROOT,ensure,sha,read,write,utc,save_rows,rows

def add_prompt(folder,text):
    p=folder/'prompts'
    p.mkdir(parents=True,exist_ok=True)
    content=text.encode('utf8')
    h=hashlib.sha256(content).hexdigest()
    path=p/(h+'.txt')
    if not path.exists():path.write_bytes(content)
    ensure(sha(path)==h,'Prompt changed')
    return h

def seal(folder,info,records,dependencies):
    tasks=folder/'cells.jsonl'
    ensure(not tasks.exists(),'Existing experiment')
    save_rows(tasks,records)
    prompts={f.stem:sha(f) for f in (folder/'prompts').glob('*.txt')}
    ensure(prompts and all(k==v for k,v in prompts.items()),'Queue digest')
    path=folder/'queue.json'
    code=[Path(__file__),ROOT/'scripts/local_reader.cpp',ROOT/'scripts/prepare_local_reader.py']
    write(path,{'utc':utc(),'design':info,'runtime':runtime_hashes(),'model':MODEL.name,
                'model_sha256':sha(MODEL),'prompts':sorted(prompts),
                'inputs':{p.relative_to(ROOT).as_posix():sha(p) for p in code+dependencies+[tasks]}})
    write(folder/'queue.lock.json',{'sha256':sha(path)})
    print('Offline queue',folder.name,len(records),'rows',len(prompts),'unique inputs',sha(path),flush=True)

def verify_queue(folder):
    p=folder/'queue.json'
    ensure(sha(p)==read(folder/'queue.lock.json')['sha256'],'Queue not locked')
    d=read(p)
    ensure(all((ROOT/k).resolve().is_relative_to(ROOT) and sha(ROOT/k)==h for k,h in d['inputs'].items()),'Input changed')
    ensure(all(sha(folder/'prompts'/(h+'.txt'))==h for h in d['prompts']),'Prompt changed')
    return d

def checked_outputs(folder):
    d=verify_queue(folder)
    lock=read(folder/'outputs.lock.json')
    ensure(lock['queue']==sha(folder/'queue.json') and set(lock['files'])==set(d['prompts']),'Wrong output batch')
    result={}
    for k,h in lock['files'].items():
        p=folder/'answers'/(k+'.json')
        ensure(sha(p)==h,'Changed output')
        rec=read(p)
        ensure(rec['digest']==k,'Answer identity')
        result[k]=rec
    return d,rows(folder/'cells.jsonl'),result

def run_offline(folder):
    lock=folder/'outputs.lock.json'
    if lock.exists():
        _,_,res=checked_outputs(folder)
        print('Already locked',len(res))
        return
    d=verify_queue(folder)
    ensure(runtime_hashes()==d['runtime'] and sha(MODEL)==d['model_sha256'],'Different runtime')
    out=folder/'answers'
    out.mkdir(exist_ok=True)
    jobs=d['prompts']
    ensure({p.stem for p in out.iterdir()}<=set(jobs),'Unknown outputs')
    start=time.perf_counter()
    with (folder/'inference.log').open('ab') as log:
        with subprocess.Popen([str(EXE),str(MODEL)],cwd=BIN,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
            try:
                ensure(proc.stdout.readline().strip()==b'READY','Local model not ready')
                for i,h in enumerate(jobs,1):
                    f=out/(h+'.json')
                    if f.exists():
                        ensure(read(f)['digest']==h,'Changed previous output')
                        continue
                    proc.stdin.write((str(folder/'prompts'/(h+'.txt'))+'\n').encode('ascii'))
                    proc.stdin.flush()
                    reply=proc.stdout.readline().rstrip(b'\r\n').split(b'\t')
                    ensure(len(reply)==4 and reply[2] in (b'end',b'limit'),'Model process interrupted')
                    prompt,n,stop,raw=reply
                    data=bytes.fromhex(raw.decode('ascii'))
                    try:answer=data.decode('utf8')
                    except UnicodeError:answer=None
                    write(f,{'digest':h,'prompt_tokens':int(prompt),'generated_tokens':int(n),'stop':stop.decode('ascii'),
                             'answer':answer,'utf8_error':answer is None,'hex_if_invalid':data.hex() if answer is None else None})
                    if i%50==0:print(folder.name,i,len(jobs),round(time.perf_counter()-start,1),flush=True)
                proc.stdin.close()
                ensure(proc.wait(timeout=120)==0,'Local runner exit')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=30)
    write(lock,{'utc':utc(),'queue':sha(folder/'queue.json'),'files':{k:sha(out/(k+'.json')) for k in jobs}})
    print('Sealed offline outputs',len(checked_outputs(folder)[2]),sha(lock),flush=True)
