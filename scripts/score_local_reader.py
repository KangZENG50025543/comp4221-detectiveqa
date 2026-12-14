"""Post-lock scoring, following the MuSiQue answer normalization convention.

Metric reference: https://github.com/StonyBrookNLP/musique/blob/main/metrics/answer.py
This implementation uses overlap counts directly. No response repair.
"""
from collections import Counter
import re
import string
import random
from prepare_local_reader import SITE,ROOT,PLAN,CROSS,DEST,read,sha,rows,write,ensure
from run_local_reader import LOCK,locked_answers
from selector_dev import MU
from reader_summary import REPORT,summarize

def normalized(s):
    merged=s.lower().translate(str.maketrans('','',string.punctuation))
    return re.sub(r'\b(?:a|the|an)\b',' ',merged).split()

def measure(predicted,answers):
    guess=normalized(predicted)
    targets=[normalized(s) for s in answers]
    def overlap(words):
        if not words or not guess:return float(words==guess)
        hits=sum((Counter(guess)&Counter(words)).values())
        return 2*hits/(len(guess)+len(words))
    return int(guess in targets),round(max(map(overlap,targets)),8)

def score(rec,group,label):
    text=(rec['answer'] or '').strip()
    ok=rec['stop']=='end' and not rec['utf8_error'] and bool(text)
    if group.startswith('musique'):
        em,f1=measure(text,[label['answer'],*label['aliases']]) if ok else (0,0.)
    else:
        ok=ok and text in set('ABCD')
        ensure(label['answer'] in set('ABCD'),'Bad option key')
        em=int(ok and text==label['answer']);f1=None
    return {'em':em,'f1':f1,'prompt_tokens':rec['prompt_tokens'],'valid':ok}

def generate():
    results=locked_answers()
    manifest=read(DEST/'protocol.json')
    ensure(manifest['ordinary'][MU.relative_to(ROOT).as_posix()]==sha(MU),'Changed source')
    for name,digest in manifest['label_hashes'].items():ensure(sha(ROOT/name)==digest,'Changed reference')
    key={r['qid']:r for f in (ROOT/'data/restricted/dev_gold.jsonl',CROSS/'gold.jsonl') for r in rows(f)}
    fresh={v['qid'] for v in rows(DEST/'restricted_gold.jsonl')}
    for r in rows(MU):
        qid='musique:'+r['id']
        if qid in fresh:key[qid]={'answer':r['answer'],'aliases':r['answer_aliases']}
    cells=rows(SITE/'arms.jsonl')
    ensure(set(key)=={r['qid'] for r in cells} and len(key)==len(cells),'Missing scoring population')
    anonymous=[]
    for row in cells:
        seen={}
        arms={}
        for k,v in row['arms'].items():
            ref=v['prompt']
            arms[k]={**score(results[ref],row['group'],key[row['qid']]),'variant':seen.setdefault(ref,len(seen))}
        anonymous.append({'group':row['group'],'status':row['status'],'arms':arms})
    random.Random(422116).shuffle(anonymous)
    protocol=read(PLAN)
    data={'local_design_sha256':sha(PLAN),'local_response_lock_sha256':sha(LOCK),
          'protocol':{k:protocol[k] for k in ('type','main','secondary','limits','arm_source','jobs','logical_cells')},
          'reader':{k:v for k,v in protocol['runtime'].items() if k!='dll_and_runner'},
          'termination_counts':dict(Counter(x['stop'] for x in results.values())),
          'anonymous':anonymous,'summary':summarize(anonymous)}
    if REPORT.exists():ensure(data==read(REPORT),'Changed score')
    else:write(REPORT,data)
    print('Scored',len(cells),'reader cases',len(results),'unique prompts',sha(REPORT))

if __name__=='__main__':generate()
