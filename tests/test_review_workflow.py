"""Synthetic checks. No model, payment, actual review form or source text required."""
from copy import deepcopy
from pathlib import Path
import json
import sys

import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'src'))
from study_packets import safe_json
from import_study_reviews import (unique_fields,checked_export,three_raters,select_exports,
                                confirmed_majority,change_profile,label_comparison)
from review_outcomes import overlay,compare
from replay_study import paired,sign_sensitivity,bottleneck,validate,analyze,DATA,EXPECTED,close

S={'answer_support':'partial','explanation_support':'full','citation_entailment':'none',
   'possible_question_issue':'unclear','consistency':'consistent'}


def mock_sheet():
    stub={'version':1,'mode':'formal','batch':'unit-test-only','n':1,'cards':{
        'x':{'response':{'abstain':False,'citations':[{'pid':7,'quote':'source'}]}},
        'y':{'evidence':[[{'pid':7,'text':'unit test source'}]],'options':{'A':'a','B':'b'}}}}
    links={'x':{'kind':'support','source':'answer'},'y':{'kind':'label','source':'question'}}
    data={'format':'detectiveqa-individual-v1','version':1,'mode':'formal','batch':'unit-test-only',
          'reviewer':'R1','stage':'support','saved_utc':'2026-01-01T00:00:00.000Z','records':{
              'x':{'values':S.copy(),'confirmed':True,'note':'','quote':'','pid':''}}}
    return stub,links,data


def label_record():
    return dict(values={'decision':'unique','option':'A'},confirmed=True,note='unit test',pid='7',quote='test source')


def test_no_prepopulated_or_unconfirmed_ratings_count():
    p,links,v=mock_sheet()
    v['records']['x']['confirmed']=False
    assert checked_export(v,p,links)==({},{})
    v['records']['x']['confirmed']=True
    assert checked_export(v,p,links)==({'answer':S},{})
    v['records']['x']['values'].pop('consistency')
    with pytest.raises(ValueError):checked_export(v,p,links)


@pytest.mark.parametrize('k,value',[('batch','changed'),('reviewer','R4'),('version',True),('mode','assisted'),
                                    ('stage','random'),('saved_utc','now')])
def test_wrong_export_metadata(k,value):
    p,links,v=mock_sheet()
    v[k]=value
    with pytest.raises(ValueError):checked_export(v,p,links)


def test_abstention_and_citations():
    p,links,v=mock_sheet()
    p['cards']['x']['response'].update({'abstain':True,'citations':[]})
    with pytest.raises(ValueError):checked_export(v,p,links)
    v['records']['x']['values']['answer_support']='not_applicable'
    with pytest.raises(ValueError):checked_export(v,p,links)
    v['records']['x']['values']['citation_entailment']='no_citations'
    checked_export(v,p,links)


def test_no_labels_before_support():
    p,links,v=mock_sheet()
    v['records']['y']=label_record()
    with pytest.raises(ValueError):checked_export(v,p,links)
    v['stage']='labels'
    assert checked_export(v,p,links)[1]['question']['option']=='A'
    v['records']['x']['confirmed']=False
    with pytest.raises(ValueError):checked_export(v,p,links)


@pytest.mark.parametrize('k,value',[('pid','6'),('quote','source test'),('quote',' '),('note',''),('values',{'decision':'ambiguous','option':'A'}),('values',{'decision':'unique','option':'C'})])
def test_no_invalid_key_correction(k,value):
    p,links,v=mock_sheet()
    v['stage']='labels'
    v['records']['y']=label_record()
    v['records']['y'][k]=value
    with pytest.raises(ValueError):checked_export(v,p,links)


def test_archive_duplicate_and_slot_conflict():
    p,links,x=mock_sheet()
    y=deepcopy(x)
    y['stage']='labels'
    y['records']['y']=label_record()
    for seq in ([x,y,x],[y,x,y]):
        out=select_exports(seq,p,links)
        assert len(out)==1 and len(out['R1'][2])==1
    y['records']['x']['values']['answer_support']='none'
    with pytest.raises(ValueError):select_exports([x,y],p,links)


def test_untrusted_html_and_duplicate_json_key():
    o={'x':'</script><img src=x>&\u2029'}
    assert '</' not in safe_json(o) and json.loads(safe_json(o))==o
    with pytest.raises(ValueError):json.loads('{"x":1,"x":2}',object_pairs_hook=unique_fields)


def test_agreement_needs_three_and_varying_labels():
    vs={s:{'i':{'f':'a'}} for s in ['R1','R2','R3']}
    assert three_raters({'R1':vs['R1']},'f')['fleiss_kappa'] is None
    assert three_raters(vs,'f')['fleiss_kappa'] is None
    for s in vs:vs[s]['j']={'f':'b'}
    assert three_raters(vs,'f')['fleiss_kappa']==1
    vs['R2']['j']['f']='a'
    result=three_raters(vs,'f')
    assert result['pairwise_observed']==pytest.approx(2/3)
    assert result['fleiss_kappa']==pytest.approx(.25)
    assert result['unanimity']==.5
    del vs['R3']['j']
    assert three_raters(vs,'f')['complete_triples']==1


def test_label_consensus_needs_same_option_and_shared_items():
    people={s:{'q':{'decision':'unique','option':v}} for s,v in zip(['R1','R2','R3'],'ABC')}
    assert not confirmed_majority(people)
    people['R3']['q']['option']='B'
    assert confirmed_majority(people)['q']['option']=='B'
    del people['R1']
    assert not confirmed_majority(people)


def test_score_overlay_does_not_edit_gold_or_change_denominators():
    gold={'1':'A','2':'B'}
    ans={'C':{'1':'A','2':None},'B':{'1':'D','2':'B'}}
    result=overlay(gold,ans,{'1':'D'})
    assert gold=={'1':'A','2':'B'} and result['alternative_keys']==1
    assert result['regraded']['C']==dict(n=2,original=1,overlay=0,gain=0,loss=1)
    assert result['regraded']['B']['overlay']==2
    with pytest.raises(ValueError):overlay(gold,ans,{'3':'B'})
    a={'1':dict(decision='unique',option='A')};b={'1':dict(decision='unique',option='D')}
    matched=label_comparison(a,b,gold,ans)
    assert matched['both_unique']==1 and matched['agreed_option_when_both_unique']==0
    assert matched['human_overlay']['n_keys']==matched['ai_overlay_same_items']['n_keys']==1


def test_assisted_change_profile_includes_unchanged_and_keeps_consistency_separate():
    h={'q':dict(S,consistency='unclear')}
    a={'q':S}
    r=change_profile(a,h,a)
    assert r['four_field_changes']=={'neither':1} and not r['including_consistency']['all_agree']
    assert compare(h,{})['paired']==0


def test_bootstrap_and_sign_flip_cluster_unit():
    rows=[{'novel':1,'hit':{'A':0,'C':1}}]*5+[{'novel':2,'hit':{'A':1,'C':0}}]
    s=paired(rows,lambda r:r['hit']['C']-r['hit']['A'],draws=200)
    assert s['mean']==pytest.approx(4/6) and s['equal_novel']==0
    assert s['cluster_95']==[-1,1]
    assert sign_sensitivity(rows)['two_sided']==1
    assert sign_sensitivity(rows[0:2])['nonzero_works']==1


def test_capacity_taxonomy():
    row=dict(clues=3,required_blocks=4,covered={'pool50':2,'C':2})
    assert bottleneck(row,'C')=='outside_pool'
    row['covered']['pool50']=3
    assert bottleneck(row,'C')=='selection_miss_within_five'
    row['required_blocks']=6
    assert bottleneck(row,'C')=='over_five_within_pool'
    row['covered']['C']=3
    row['required_blocks']=5
    assert bottleneck(row,'C')=='complete'


def test_replay_if_present():
    if not DATA.exists():pytest.skip('No masked outcomes in this checkout')
    rows=json.loads(DATA.read_text())
    assert close(analyze(rows),json.loads(EXPECTED.read_text()))
    rows[0]['source']='not allowed'
    with pytest.raises(ValueError):validate(rows)
