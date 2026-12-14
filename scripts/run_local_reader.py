"""Run prehashed prompts through a local GGUF process. No network client or labels."""
from pathlib import Path
import subprocess
import time
from prepare_local_reader import SITE,ROOT,BIN,EXE,MODEL,PLAN,PROMPTS,runtime_hashes
from study_transport import read,rows,write,sha,ensure,utc

LOCK=SITE/'answers.lock.json'
ANS=SITE/'answers'

def verified(setup=False):
    ensure(sha(PLAN)==read(SITE/'design.lock.json')['sha256'],'Wrong plan')
    p=read(PLAN)
    for k,v in p['fixed'].items():ensure(sha(ROOT/k)==v,'Changed file '+k)
    ids=[x['digest'] for x in rows(SITE/'input_digests.jsonl')]
    ensure(ids==sorted(set(ids)) and len(ids)==p['jobs'],'Queue changed')
    for k in ids:
        ensure(len(k)==64 and set(k)<=set('0123456789abcdef') and sha(PROMPTS/(k+'.txt'))==k,'Changed prompt')
    if setup:
        ensure(sha(MODEL)==p['runtime']['sha256'] and runtime_hashes()==p['runtime']['dll_and_runner'],'Runtime changed')
    return ids

def locked_answers():
    ids=verified()
    lock=read(LOCK)
    ensure(sha(PLAN)==lock['design'] and set(lock['outputs'])==set(ids),'Wrong output set')
    out={}
    for k in ids:
        f=ANS/(k+'.json')
        ensure(sha(f)==lock['outputs'][k],'Changed output')
        out[k]=read(f)
        ensure(out[k]['digest']==k,'Mismatched answer')
    return out

def run():
    if LOCK.exists():print('Verified',len(locked_answers()));return
    ids=verified(True)
    ANS.mkdir(exist_ok=True)
    ensure({p.stem for p in ANS.iterdir()}<=set(ids),'Unknown existing answer')
    start=time.perf_counter()
    with (SITE/'inference.log').open('ab') as log:
        with subprocess.Popen([str(EXE),str(MODEL)],cwd=BIN,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
            try:
                ensure(proc.stdout.readline().strip()==b'READY','Local process not ready')
                for i,k in enumerate(ids,1):
                    f=ANS/(k+'.json')
                    if f.exists():
                        ensure(read(f)['digest']==k,'Mismatched previous output')
                        continue
                    proc.stdin.write((str(PROMPTS/(k+'.txt'))+'\n').encode('ascii'))
                    proc.stdin.flush()
                    line=proc.stdout.readline().rstrip(b'\r\n').split(b'\t')
                    ensure(len(line)==4 and line[2] in (b'end',b'limit'),'Local runtime interrupted. Check log.')
                    prompt,length,stop,raw=line
                    data=bytes.fromhex(raw.decode('ascii'))
                    try:answer=data.decode('utf8');invalid=False
                    except UnicodeError:answer=None;invalid=True
                    write(f,{'digest':k,'prompt_tokens':int(prompt),'generated_tokens':int(length),
                          'stop':stop.decode('ascii'),'answer':answer,'utf8_error':invalid,
                          'hex_if_invalid':data.hex() if invalid else None})
                    if i%25==0:print('offline',i,'/',len(ids),'seconds',round(time.perf_counter()-start,1),flush=True)
                proc.stdin.close()
                ensure(proc.wait(timeout=120)==0,'Runner exit error')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=30)
    write(LOCK,{'utc':utc(),'design':sha(PLAN),'outputs':{k:sha(ANS/(k+'.json')) for k in ids}})
    print('Sealed',len(locked_answers()),'offline completions',sha(LOCK),flush=True)

if __name__=='__main__':run()
