"""Read each extract in isolation. Post-hoc sensitivity, using locked development excerpts."""
from pathlib import Path
from collections import Counter
import sys,random,argparse,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from quote_reading_dev import SELECT,READER,parse_set,verified,checked_outputs
from prepare_local_reader import prompt
from offline_probe import add_prompt,seal,run_offline
from study_transport import read,rows,sha,ensure
from selector_dev import DEST,CROSS,MU,verify
from score_local_reader import score
from review_outcomes import unchanged_or_new
from single_summary import REPORT,summarize

DIR=ROOT/'runs/singletons_dev_20261219'

def prepare():
    verified()
    ensure(not DIR.exists(),'Existing experiment')
    pc,selected,sout=checked_outputs(SELECT)
    qc,readers,prior=checked_outputs(READER)
    jobs=[]
    for job,r in zip(selected,readers,strict=True):
        qid=job['qid'];g=job['group'];query=job['query']
        ensure(qid==r['qid'],'Question mismatch')
        for key,arm,first in [('archived','actual_all','actual_first'),('ranked','rank','one')]:
            if key=='archived':
                if len(job['archived'])<2:continue
                texts=[q['quote'] for q in job['archived']]
                top_index=0
            else:
                seq=parse_set(sout[job['rank']],len(job['units']))
                if seq is None:
                    ensure(r['arms']['rank'] is None,'Missing selection')
                    continue
                texts=[job['units'][i-1]['text'] for i in sorted(seq)]
                top_index=sorted(seq).index(seq[0])
            first_hash=r['arms'][first]['prompt'];all_hash=r['arms'][arm]['prompt']
            ensure((READER/'prompts'/(all_hash+'.txt')).read_bytes()==prompt(g,query,texts).encode('utf8'),'Original set drift')
            ensure((READER/'prompts'/(first_hash+'.txt')).read_bytes()==prompt(g,query,[texts[top_index]]).encode('utf8'),'First drift')
            def submit(content):
                from hashlib import sha256
                msg=prompt(g,query,content)
                k=sha256(msg.encode('utf8')).hexdigest()
                return k if k in prior else add_prompt(DIR,msg)
            jobs.append({'qid':qid,'group':g,'selection':key,'top':top_index,
                'all':all_hash,'reverse':submit(texts[::-1]),'singles':[submit([s]) for s in texts]})
    ensure(Counter(v['selection'] for v in jobs)==dict(archived=40,ranked=155),'Study count')
    plan={'stage':'Post-hoc follow-up after first-versus-set outcomes. Fixed passages, same local reader. No answers or ratings supplied.',
          'main':'All archived quotations vs every singleton on 40 November development answers with at least two verbatim citations. Test reversed order as a sensitivity.',
          'other':'Repeat on all 155 valid relevance-ranked three-extract sets. One invalid QuALITY selection is excluded and remains a failure in the earlier full-denominator study.',
          'interpretation':'Any singleton correct is hindsight, not a usable selector. All-correct while every single fails does not prove reasoning. Guessing and answer-bearing text remain possible. First refers to the first archived citation or highest-ranked extract. Combined ranked extracts follow source order. No pooling between families.'}
    seal(DIR,plan,jobs,[Path(__file__),ROOT/'scripts/single_summary.py',SELECT/'outputs.lock.json',READER/'outputs.lock.json'])

def generate():
    verified()
    proc,jobs,replies=checked_outputs(DIR)
    pc,_,old=checked_outputs(READER)
    ensure(proc['model_sha256']==pc['model_sha256'] and not set(old)&set(replies),'Runtime or cache mismatch')
    all_recs={**old,**replies}
    verify(True)
    labels={v['qid']:v for f in [ROOT/'data/restricted/dev_gold.jsonl',CROSS/'gold.jsonl',DEST/'restricted_gold.jsonl'] for v in rows(f)}
    for v in rows(MU):
        q='musique:'+v['id']
        if q in labels:labels[q].update(answer=v['answer'],aliases=v['answer_aliases'])
    tbl=[]
    for row in jobs:
        def measure(k):
            x=score(all_recs[k],row['group'],labels[row['qid']])
            return {'hit':x['em'],'valid':x['valid']}
        tbl.append({'selection':row['selection'],'group':row['group'],'top':row['top'],
            'single':[measure(k) for k in row['singles']],'all':measure(row['all']),'reverse':measure(row['reverse'])})
    random.Random(422121).shuffle(tbl)
    result={'protocol_sha256':sha(DIR/'queue.json'),'output_lock_sha256':sha(DIR/'outputs.lock.json'),
            'model':proc['model'],'design':proc['design'],'new_calls':len(replies),'anonymous':tbl,'summary':summarize(tbl)}
    unchanged_or_new(REPORT,result)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('prepare','run','score'))
    action=p.parse_args().action
    if action=='prepare':prepare()
    elif action=='run':run_offline(DIR)
    else:generate()
