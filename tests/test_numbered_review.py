"""Synthetic numbered replies only. Preserves each answer ID in repeated questions."""
from pathlib import Path
import sys
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/k) for k in ('src','scripts')]
from normalize_numbered_review import normalize,SCHEMA,SOURCE_MAP,NAMES
from test_team_markdown import samples

def data():
    plan,p,links,drafts,_=samples()
    slot='R2'
    order=p['orders'][slot]
    pairs=[]
    for n,k in enumerate(order[20:],21):
        pairs.append([next(i for i,other in enumerate(order[:20],1)
                           if plan['keys'][other]['qid']==plan['keys'][k]['qid']),n])
    moved=pairs[0]
    items=[]
    for i,k in enumerate(order,1):
        card=p['cards'][k]
        initial={a:NAMES[card['draft'][b]] for a,b in SOURCE_MAP.items()}
        verdict=initial.copy();changes=[]
        if i in moved:
            verdict['question_issue']='有'
            changes=[{'field':'question_issue','from':'未见','to':'有','note':f'SYNTHETIC {i}'}]
        items.append({'no':i,'answer':card['response']['answer'],'initial':initial,'verdict':verdict,
                      'mark':'有不同意见' if changes else '五项都同意','agree':not changes,'changes':changes})
    return {'reviewer':slot,'batch':p['batch'][:16],'schema':SCHEMA,'items':items,'duplicate_pairs':pairs,
            'summary':{'total':24,'agree':22,'disagree':2,'disagree_items':sorted(moved)}},p,links,plan,'2000-01-01T00:00:00Z'

def test_numbered_pair_and_both_notes():
    raw,p,links,plan,time=data()
    raw['items'].reverse()
    out,stats=normalize(raw,p,links,plan,time)
    assert stats['distinct_questions']==20 and len(out['records'])==24
    i,j=raw['duplicate_pairs'][0]
    assert stats['primary_changes']==[i] and stats['cross_check_changes']==[j]
    for n in (i,j):
        r=out['records'][p['orders']['R2'][n-1]]
        assert r['values']['possible_question_issue']=='yes' and r['note']==f'SYNTHETIC {n}'

@pytest.mark.parametrize('bad',['wrong_batch','wrong_baseline','wrong_letter','duplicate_index','missing','internal_conflict','wrong_field','bad_pair','summary'])
def test_invalid_numbered_replies(bad):
    raw,*rest=data()
    row=raw['items'][0]
    if bad=='wrong_batch':raw['batch']='other'
    elif bad=='wrong_baseline':row['initial']['question_issue']='有'
    elif bad=='wrong_letter':row['answer']='different'
    elif bad=='duplicate_index':row['no']=2
    elif bad=='missing':raw['items'].pop()
    elif bad=='internal_conflict':row['agree']=not row['agree']
    elif bad=='wrong_field':next(x for x in raw['items'] if x['changes'])['changes'][0]['field']='consistency'
    elif bad=='bad_pair':raw['duplicate_pairs'][0][1]=1
    else:raw['summary']['agree']=24
    with pytest.raises(ValueError):normalize(raw,*rest)
