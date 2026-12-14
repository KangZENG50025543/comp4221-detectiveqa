"""No API calls. Exercise study boundaries and paired conclusions on synthetic cases."""
import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from study_transport import make_task,check_body,price,parse_http
from study_design import verify_groups
from study_score import paired
from study_answer import visible_blocks
from prepare_annotation_check import check_proposal
from compare_study_reviews import summarize


def test_resampling_keeps_novels_intact():
    result=paired([(1,1,0)]*9+[(2,0,1)],draws=1000)
    assert result['mean']==pytest.approx(.8)
    assert result['equal_novel_mean']==pytest.approx(0)
    assert result['cluster_95_percentile']==[-1,1]
    assert result['leave_one_novel_out']=={'1':-1.0,'2':1.0}
    assert paired([(1,1,1)])['cluster_95_percentile'] is None


def test_exposure_applies_to_unseen_questions_in_same_novel():
    g={'ids':['zh-human-79-1']+['zh-human-144-'+str(i) for i in range(19)],'n':20,'books':[79,144]}
    g['review_ids']=g['ids']
    g['excluded_test_ids']={}
    with patch('study_design.read',side_effect=[{'test_ids':g['ids'],'dev_books':[27]},
              {'previous_detectiveqa_test_exposure':{'book_ids':[79]}}]):
        with pytest.raises(ValueError,match='Book exposure'):verify_groups(g)


def test_reveal_rejected_even_if_quote_matches():
    q={'book_id':1,'cutoff_exclusive':2}
    chunks=[{'id':1,'bge_tokens':3,'spans':[{'pid':2,'start':0,'end':3}],'text':'[2]end'}]
    with patch('study_answer.read',return_value=[{'pid':1,'text':'abc'},{'pid':2,'text':'end'}]):
        with pytest.raises(ValueError,match='outside'):visible_blocks(q,chunks)


def test_reject_metadata_inside_evidence_even_when_rehashed():
    i='i'+'0'*22
    data={'item_id':i,'question':'q','options':{},'evidence':[{'fragments':[{'gold_pids':[123]}]}]}
    task=make_task(i,'test',data,'deepseek-flash',512,{'condition':'A'})
    with pytest.raises(ValueError,match='Private metadata'):
        check_body(task,{'model':'deepseek-flash','system':'test','max_tokens':512,'role':'answer'})


def test_annotation_rejects_stitched_quote_and_unjustified_option():
    task={'id':'i','body':{'messages':[{}, {'content':json.dumps({'evidence':[{'pid':1,'text':'ab'},{'pid':2,'text':'cd'}]})}]}}
    rec={'errors':[],'parsed':{'item_id':'i','decision':'unique','option':'B','note':'check','citations':[{'pid':1,'quote':'abcd'}]}}
    assert check_proposal(task,rec)==['quote_outside_visible_pid']
    rec['parsed'].update(decision='ambiguous',citations=[])
    assert check_proposal(task,rec)==['nonunique_option']


def test_shared_draft_concordance_separate_from_accuracy():
    rows=[({'f':'x'},{'f':'y'},{'f':'x'}),({'f':'y'},{'f':'x'},{'f':'x'}),({'f':'x'},{'f':'x'},{'f':'y'})]
    r=summarize(rows,['f'])
    assert r['all_fields_agree']==1
    assert r['by_field']['f']['same_change']==1
    assert r['by_field']['f']['ai_only']==1
    assert r['by_field']['f']['human_only']==1


def test_budget_incomplete_usage_is_never_a_zero_charge():
    u={'prompt_tokens':1000,'prompt_cache_hit_tokens':100,'prompt_cache_miss_tokens':900,'completion_tokens':200}
    assert price('deepseek-v4-pro',u)==pytest.approx(.01353)
    assert price('deepseek-flash',u)==pytest.approx(.003404)
    assert price('deepseek-flash',{**u,'prompt_tokens':1}) is None
    assert parse_http(None,None,'deepseek-flash')['peak_cny'] is None
