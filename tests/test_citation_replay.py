"""Offline tests on synthetic examples and anonymous aggregates only."""
from pathlib import Path
from copy import deepcopy
import sys,json
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from quote_reading_dev import extract_units,parse_set
from citation_scope_dev import displaced,make_input
from scope_summary import compare
from verify_team_results import consistency
from verify_citations import get,verify
from single_summary import stats

def test_control_uses_only_visible_non_original_passages():
    cite=[{'pid':1,'quote':'team'},{'pid':1,'quote':'text'}]
    frags=[{'pid':1,'text':'team and text'},{'pid':2,'text':'other lines of local letters.'}]
    repl=displaced(cite,frags,'fixture')
    assert all(v['pid']==2 and v['quote'] in frags[1]['text'] for v in repl)
    assert [len(c['quote']) for c in repl]==[4,4] and repl==displaced(cite,frags,'fixture')
    assert displaced(cite,frags[:1],'fixture') is None

def test_background_is_the_only_difference():
    obj={'question':'SYNTHETIC','options':None}
    ans={'answer':'one','brief_reason':'test'}
    ci=[{'pid':1,'quote':'one'}]
    f=[{'pid':1,'text':'one for test'}]
    def parse(enabled):
        return json.loads(make_input(obj,ans,ci,f,enabled).split('<|im_start|>user\n')[1].split('<|im_end|>')[0])
    a,b=parse(True),parse(False)
    assert a.pop('background')==f and b.pop('background')==[] and a==b
    with pytest.raises(ValueError):make_input(obj,ans,[{'pid':1,'quote':'invisible'}],f,True)

def test_index_selector_rejects_repairs():
    def rec(text):return {'stop':'end','answer':text,'utf8_error':False}
    assert parse_set(rec('[3,2,1]'),3)==[3,2,1]
    for out in ['[true,2,3]','[0,1,2]','[1,2]','[1,2,3] explanation','[1,1,2]','[1,2,4]']:
        assert parse_set(rec(out),3) is None

def test_extraction_preserves_titles_and_offsets():
    text='Synthetic title\nStart. Middle. End.'
    block=[{'text':text,'spans':[{'pid':9,'start':0,'end':len(text)}]}]
    paras=[{'pid':9,'text':text}]
    units=extract_units('musique_new',block,paras)
    assert [v['i'] for v in units]==[1,2,3] and all(v['pid']==9 for v in units)
    assert units[1]['text']=='Synthetic title\nMiddle.'
    block[0]['spans'][0]['end']-=1
    with pytest.raises(ValueError):extract_units('musique_new',block,paras)

def test_full_rating_pairs_exclude_invalid_outputs():
    rows=[{'dataset':'test','n_cites':2,'labels':{'original_visible':a,'original_quotes':b}}
          for a,b in [('full','partial'),('full',None),('none','full'),('full','full')]]
    result=compare(rows,'background')
    assert result['eligible']==4 and result['paired']==3
    assert result['first_full']==result['second_full']==2 and result['same_label']==1

def test_singletons_distinguish_order_from_composition():
    def m(x):return dict(hit=x,valid=True)
    v=[dict(top=0,all=m(1),reverse=m(1),single=[m(0),m(1)]),
       dict(top=0,all=m(1),reverse=m(0),single=[m(0),m(0)])]
    r=stats(v)
    assert r['first_missed_other_single_available']==1 and r['only_combined']==1 and r['only_combined_both_orders']==0

def test_human_matrices_and_conflicting_rollups():
    z=get('team_aggregate')
    consistency(z)
    a=deepcopy(z);a['received']['primary']=72
    with pytest.raises(ValueError):consistency(a)
    b=deepcopy(z);b['support_by_correctness']['correct']['ratings']['full']+=1
    with pytest.raises(ValueError):consistency(b)

def test_offline_anonymous_reconstruction():
    verify()
