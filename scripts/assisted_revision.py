"""Validate and freeze the agent's own judgments before a shared-start AI-only arm."""
import argparse
from pathlib import Path
from assisted_allocation import BASE,PLAN,ROOT,checked,FIELDS
from study_transport import read,write,ensure,sha,utc,locked,freeze_batch,rid_for,make_task
from prepare_study_reviews import RULES,CORRECT,errors,NAMES,review_data
from study_packets import body

BATCH='review_shared_20261215'
LOCK=BASE/'draft.lock.json'

def validated():
    plan,cards=checked()
    origin,_,tasks,_=locked(NAMES['formal'])
    old={t['id']:t for t in tasks}
    drafts={}
    folder=BASE/'drafts'
    ensure({p.name for p in folder.iterdir()}=={k+'.json' for k in cards},'Missing or unexpected file')
    for k,link in plan['keys'].items():
        draft=read(folder/(k+'.json'))
        bad=errors(dict(old[link['pro_id']],id=k),{'parsed':draft,'errors':[]})
        ensure(not bad,k+': '+str(bad))
        ensure(len(draft['note'])<=130 and len(set(draft['pids']))==len(draft['pids']),'Draft length or duplicate pid '+k)
        drafts[k]=draft
    return plan,cards,drafts,origin,old

def hashes():
    return {k.name:sha(k) for k in sorted((BASE/'drafts').glob('*.json'))}

def seal():
    plan,cards,drafts,_,_=validated()
    ensure(not LOCK.exists(),'Already locked')
    write(LOCK,{'plan_sha256':sha(PLAN),'drafts':hashes(),'utc':utc(),
                'requested_agent':'Sol 6.1','fields':list(FIELDS),
                'method':'One separate AI agent with masked inputs, one session, no answer key or other reviewers. No independent human judgments. Context may carry across items.',
                'validator_sha256':sha(Path(__file__))})
    print('Agent ratings locked',len(drafts),sha(LOCK))

def get():
    lock=read(LOCK)
    ensure(sha(PLAN)==lock['plan_sha256'] and hashes()==lock['drafts'] and sha(Path(__file__))==lock['validator_sha256'],'Drafts or validator changed')
    return validated()

def prepare():
    plan,cards,drafts,origin,old=get()
    tasks=[]
    for k in plan['shared_start']:
        entry=plan['keys'][k]
        orig=old[entry['pro_id']]
        rid=rid_for(BATCH,k)
        item=body(orig)
        data=review_data(rid,item,item['response'],drafts[k])
        ensure(data['initial_review']=={field:drafts[k][field] for field in FIELDS+('note','check')},'Unequal initial ratings')
        meta={**orig['meta'],'initial_provided':True,'alias':k}
        tasks.append(make_task(rid,RULES+'\n'+CORRECT,data,'deepseek-v4-pro',640,meta))
    tasks.sort(key=lambda t:t['id'])
    ensure(len(tasks)==20==len({t['meta']['qid'] for t in tasks}),'One per question')
    design={'phase':'paired AI revision, prior to any team ratings','unit':'one masked response',
            'masked':True,'no_human_outcomes_or_answer_keys':True,'no_condition_names':True,
            'analysis':plan['analysis'],'shared_draft':'All five ratings, note and check. Equal visible evidence, no draft PID list in either arm. Original fragment offsets are present in the API transport.'}
    return freeze_batch(BATCH,tasks,'review',design,
      [PLAN,LOCK,BASE/'allocation.lock.json',origin/'tasks.jsonl',Path(__file__),ROOT/'scripts/prepare_study_reviews.py'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('seal','prepare','check'))
    mode=parser.parse_args().action
    if mode=='seal':seal()
    elif mode=='prepare':prepare()
    else:print('Verified',len(get()[2]),'drafts')
