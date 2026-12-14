"""Compile standalone private pages from byte-locked, method-masked questions.

No export contains passages, answer keys, AI judgments (except the participant's
own accepted/edited scores in the optional assisted group) or method names.
"""
from pathlib import Path
import hashlib
import json
import random
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_transport import ensure,hash_obj,sha,locked
from prepare_study_reviews import errors,NAMES
from prepare_annotation_check import ANNO
from review_outcomes import ALL
from study_design import check_design

FOLDER = ROOT/'output'/'team_review'
PAGE = ROOT/'scripts'/'review_interface.html'
FILES = {'formal':'01_formal.html', 'assisted':'02_optional_assisted.html'}
SLOTS = ('R1','R2','R3')
VERSION = 1


def body(task):
    return json.loads(task['body']['messages'][1]['content'])


def compact_review(t, initial=None):
    data=body(t)
    allowed={'response','question','options','evidence'}
    ensure(set(data)==allowed|{'item_id'},'Unexpected cue')
    item={f:data[f] for f in sorted(allowed)}
    ensure(set(item['response'])=={'answer','abstain','brief_reason','citations'},'Unexpected output')
    ensure(all(set(c)=={'chunk_id','fragments'} for c in item['evidence']), 'Unexpected block')
    ensure(all(set(f)=={'text','pid','start','end'} for c in item['evidence'] for f in c['fragments']), 'Unexpected fragment')
    item['evidence']=[[{'pid':f['pid'],'text':f['text']} for f in c['fragments']] for c in item['evidence']]
    if initial is not None:
        item['draft']={k:initial[k] for k in ALL+('check','note')}
    return item


def card_key(mode, kind, rid):
    return hashlib.sha256(('private-view-v1/'+mode+'/'+kind+'/'+rid).encode()).hexdigest()[:18]


def make_packet(mode):
    """Private link entries never go into the HTML page."""
    ensure(mode in FILES,'Unknown study')
    formal = mode=='formal'
    if formal:
        check_design()
    out,_,ts,rs=locked(NAMES['formal' if formal else 'draft'])
    # Formal responses are read only for hash verification. They never populate a view.
    questions={}
    keys={}
    cards={}
    for t in ts:
        rid=t['id']
        m=t['meta']
        k=card_key(mode,'support',rid)
        ensure(formal or not errors(t,rs[rid]),'Unvalidated initial suggestion')
        cards[k]=compact_review(t,None if formal else rs[rid]['parsed'])
        keys[k]={'kind':'support','source':m['source_id'],'qid':m['qid'],'condition':m['condition']}
        questions.setdefault(m['qid'],[]).append(k)
    reps=3 if formal else 4
    expect=set('ABC' if formal else 'ABCN')
    ensure(len(questions)==20 and all({keys[k]['condition'] for k in group}==expect and len(group)==reps
                                     for group in questions.values()),'Incomplete blinded sample')
    audit=[]
    if formal:
        _,_,at,_=locked(ANNO['formal'])
        for t in at:
            data=body(t)
            ensure(set(data)=={'item_id','question','options','evidence'} and
                   all(set(x)=={'pid','text'} for x in data['evidence']),'Unexpected annotation cue')
            k=card_key(mode,'label',t['id'])
            q=t['meta']['qid']
            ensure(q in questions and data['question']==cards[questions[q][0]]['question'] and
                   data['options']==cards[questions[q][0]]['options'],'Different annotation input')
            keys[k]={'kind':'label','source':q,'qid':q}
            cards[k]={'question':data['question'],'options':data['options'],'evidence':[data['evidence']]}
            audit.append(k)
        ensure({keys[k]['qid'] for k in audit}==set(questions) and len(audit)==20,'Incomplete audit sample')
    ensure(len(keys)==len(ts)+len(audit)==len(cards),'Duplicate card')
    # Cyclic condition assignment per question balances the three presentation positions
    # across participants. Every block sees every question only once.
    seed=random.Random(422107)
    for q in sorted(questions):
        seed.shuffle(questions[q])
    orders={}
    for j,slot in enumerate(SLOTS):
        rng=random.Random(422108+j)
        order=[]
        for turn in range(reps):
            group=sorted(questions)
            rng.shuffle(group)
            if order and keys[order[-1]]['qid']==group[0]:
                group=group[1:]+group[:1]
            order.extend(questions[q][(j+turn)%reps] for q in group)
        tail=list(audit)
        rng.shuffle(tail)
        orders[slot]=order+tail
        ensure(len(order+tail)==len(set(order+tail))==len(cards),'Broken randomization')
    data={'mode':mode,'version':VERSION,'n':len(ts),'cards':cards,'orders':orders,'fields':list(ALL)}
    return {**data,'batch':hash_obj(data)},keys


def safe_json(payload):
    return (json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(',',':'))
            .replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
            .replace('\u2028',r'\u2028').replace('\u2029',r'\u2029'))


def build(mode):
    payload,private=make_packet(mode)
    page=PAGE.read_text(encoding='utf8')
    ensure(page.count('@@PACKET@@')==1,'Missing page data location')
    text=page.replace('@@PACKET@@',safe_json(payload))
    ensure(not any(v['qid'] in text or v['source'] in text for v in private.values()),'Unmasked source')
    FOLDER.mkdir(exist_ok=True,parents=True)
    dest=FOLDER/FILES[mode]
    dest.write_text(text,encoding='utf8',newline='\n')
    print(mode,payload['batch'],sha(dest),len(private),dest.stat().st_size)


if __name__=='__main__':
    for mode in FILES:
        build(mode)
