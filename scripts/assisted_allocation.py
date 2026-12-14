"""Freeze a balanced assisted verification packet before any new draft is seen.

The November pilot, the December protocol and raw responses remain read-only.
"""
from pathlib import Path
from collections import Counter
import random
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_transport import ensure,sha,read,rows,write,hash_obj,utc,locked,save_rows
from study_design import check_design,SITE
from study_packets import compact_review,SLOTS,body
from prepare_study_reviews import NAMES,RULES,errors
BASE=ROOT/'runs/agent_review_20261215'
SEED=422115
PLAN=BASE/'plan.json'
FRONT=BASE/'for_agent'
FIELDS=('answer_support','explanation_support','citation_entailment','possible_question_issue','consistency')


def assignment(entries):
    rng=random.Random(SEED)
    qids=sorted({e['qid'] for e in entries.values()})
    rng.shuffle(qids)
    methods=list('ABC')
    rng.shuffle(methods)
    index={(v['qid'],v['condition']):k for k,v in entries.items()}
    ensure(len(qids)==20 and len(entries)==60==len(index),'Missing study cell')
    jobs={r:[] for r in SLOTS}
    for j,q in enumerate(qids):
        for i,r in enumerate(SLOTS):
            jobs[r].append(index[q,methods[(i+j)%3]])
    # First 20 per person give one primary rating per item. Preselect six
    # common cards on different questions, with two owners and two per method.
    common=[index[qids[j],methods[(j+j//3)%3]] for j in (0,1,3,4,6,7)]
    for r in SLOTS:
        others=[k for k in common if k not in jobs[r]]
        rng.shuffle(jobs[r])
        rng.shuffle(others)
        jobs[r]+=others
        ensure(len(set(jobs[r]))==24 and Counter(entries[k]['condition'] for k in jobs[r])==Counter(A=8,B=8,C=8),'Slot imbalance')
    counts=Counter(k for seq in jobs.values() for k in seq)
    ensure(all(counts[k]==(3 if k in common else 1) for k in entries),'Coverage')
    ensure(len({k for seq in jobs.values() for k in seq[:20]})==60,'Primary owner mismatch')
    # One single-answer, shared-draft correction per question, balancing the
    # method and owner so the remaining provider budget is never exceeded.
    paired=[index[q,methods[(j+(j//3 if j<9 else j%3))%3]] for j,q in enumerate(qids)]
    ensure(len(set(paired))==20 and set(common)<=set(paired),'Matched allocation')
    return jobs,common,paired


def inputs():
    _,screen=check_design()
    origin,_,ts,_=locked(NAMES['formal'])
    seq={t['meta']['source_id']:t for t in ts}
    ensure(len(seq)==60 and {t['meta']['qid'] for t in ts}==set(screen['review_ids']),'Wrong source')
    # No correctness labels, AI evaluations, model IDs or gold enter the agent directory.
    qids=sorted(screen['review_ids'])
    rng=random.Random(SEED+1)
    groups={q:sorted([k for k,t in seq.items() if t['meta']['qid']==q]) for q in qids}
    for v in groups.values():rng.shuffle(v)
    order=[]
    for turn in range(3):
        rng.shuffle(qids)
        order.extend(groups[q][turn] for q in qids)
    private={};public={}
    for j,source in enumerate(order,1):
        key='r%02d'%j
        t=seq[source]
        m=t['meta']
        private[key]={'source':source,'qid':m['qid'],'condition':m['condition'],'pro_id':t['id']}
        public[key]={'item_id':key,**compact_review(t)}
    return origin,private,public


def create():
    origin,keys,cards=inputs()
    jobs,common,paired=assignment(keys)
    ensure(not BASE.exists(),'New study already started')
    FRONT.mkdir(parents=True)
    (BASE/'drafts').mkdir()
    for k,v in cards.items():write(FRONT/(k+'.json'),v)
    (FRONT/'rubric.txt').write_text(RULES+'\n本次输入中的 evidence 是片段数组，每片由若干 pid 和 text 构成。同一题可能出现多次，只使用本条可见的材料。初评不可参照别条。',encoding='utf8')
    design={
      'frozen_utc':utc(),'name':'assisted verification of preselected 60 responses',
      'amendment':'Separate descriptive addition after automatic results. The original plan for three unassisted raters remains uncompleted. Do not pool them.',
      'seed':SEED,'n':60,'source_tasks_sha256':sha(origin/'tasks.jsonl'),
      'prior_independent_review_lock_sha256':sha(origin/'responses.lock.json'),
      'design_sha256':sha(SITE/'design.json'),'code_sha256':sha(Path(__file__)),
      'input_hashes':{f.name:sha(f) for f in sorted(FRONT.iterdir())},
      'keys':keys,'order':jobs,'overlap':common,'shared_start':paired,
      'analysis':[
        'All 60 have a new AI suggestion, a previous independent Pro review and one assigned primary human verifier. Never pool duplicate confirmations.',
        'Each participant has 20 primary reviews and 4 extra cross-checks. Six shared responses allow descriptive concordance only, with shared anchoring.',
        'A secondary Pro correction is planned on 20 preassigned single responses, one per question, using the exact same initial ratings and prompts shown as hints to the team. Invalid requests remain missing.',
        'Main descriptive comparison on the 20 selected cases is a joint five-field decision-change table relative to the common draft. Also give each field and the four historical dimensions. Missing cases stay missing.',
        'The full 60 can compare assisted human and independently rated Pro results with the raw draft separately. Differences in access to the initial ratings are a confound. Neither reviewer is ground truth.',
        'Never edit the original key, evidence or main scores. Do not count UI defaults as confirmations.']}
    write(PLAN,design)
    write(BASE/'allocation.lock.json',{'plan_sha256':sha(PLAN)})
    print('Locked allocations and prepared',len(cards),'masked cases',sha(PLAN))


def checked():
    ensure(sha(PLAN)==read(BASE/'allocation.lock.json')['plan_sha256'],'Allocation changed')
    d=read(PLAN)
    ensure(d['code_sha256']==sha(Path(__file__)),'Design script changed')
    ensure(all(sha(FRONT/k)==v for k,v in d['input_hashes'].items()),'Modified inputs')
    src,keys,cards=inputs()
    ensure(keys==d['keys'] and sha(src/'tasks.jsonl')==d['source_tasks_sha256']
           and sha(src/'responses.lock.json')==d['prior_independent_review_lock_sha256'],'Mismatched independent prompts')
    ensure(all(read(FRONT/(k+'.json'))==v for k,v in cards.items()),'Card mismatch')
    return d,cards


if __name__=='__main__':create()
