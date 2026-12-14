"""Regression tests for the assisted amendment and development probes. Synthetic only."""
from pathlib import Path
import sys
from copy import deepcopy
import json
from collections import Counter
import itertools
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from assisted_allocation import assignment,FIELDS
from build_fast_review import page_template
from import_assisted_team import validated_exports,ownership,changes,summary
from selector_dev import choose,lexical,signatures
from score_selector_dev import ceiling
from selector_summary import bootstrap
from prepare_local_reader import controls,prompt
from score_local_reader import measure,score
from reader_summary import sign_test

def fixture():
    keys={f'test_{q}_{arm}':{'qid':str(q),'condition':arm} for q in range(20) for arm in 'ABC'}
    order,common,paired=assignment(keys)
    plan={'order':order,'overlap':common,'shared_start':paired,'keys':keys}
    payload={'version':1,'mode':'team','batch':'synthetic','n':24,'orders':order,
             'cards':{k:{'response':{'abstain':False,'citations':[{}]}} for k in keys}}
    links={k:{'kind':'support','source':k} for k in keys}
    v=dict(zip(FIELDS,['full','partial','none','no','consistent']))
    base={k:dict(v) for k in keys}
    objs=[{'format':'detectiveqa-individual-v1','version':1,'mode':'team','batch':'synthetic','stage':'support',
           'reviewer':s,'saved_utc':'2000-01-01T00:00:00Z',
           'records':{k:{'values':dict(v),'confirmed':True,'note':'','pid':'','quote':''} for k in seq}}
           for s,seq in order.items()]
    return plan,payload,links,base,objs

def test_amendment_balanced():
    p,*_=fixture()
    assert len(set(p['shared_start']))==20 and len(set(p['overlap']))==6
    assert set(p['overlap'])<=set(p['shared_start'])
    assert len({p['keys'][r]['qid'] for r in p['shared_start']})==20
    for seq in p['order'].values():
        assert len(set(seq))==24 and len({p['keys'][r]['qid'] for r in seq[:20]})==20
        assert Counter(p['keys'][r]['condition'] for r in seq)==dict(A=8,B=8,C=8)
    assert Counter(Counter(itertools.chain(*p['order'].values())).values())=={1:54,3:6}

def test_never_impute_or_substitute():
    p,payload,links,drafts,objs=fixture()
    r=summary(p,{},drafts,drafts,{}, {})
    assert r['human'] is None and r['received']['confirmed']==0
    k=p['overlap'][0]
    owner=next(o for o in objs if k in p['order'][o['reviewer']][:20])
    owner['records'][k]['confirmed']=False
    exports=validated_exports(objs,payload,links)
    r=summary(p,exports,drafts,drafts,{j:drafts[j] for j in p['shared_start']},{})
    assert r['received']['primary']==59 and not r['received']['complete']
    assert r['human']['shared_start_first_human_second_AI']['paired']==19
    assert r['human']['extra_check_descriptive'][FIELDS[0]]['complete_triples']==5
    assert k not in ownership({s:x[1] for s,x in exports.items()},p)

def test_no_pooling():
    p,payload,links,drafts,objs=fixture()
    exports=validated_exports(objs+[objs[0]],payload,links)
    r=summary(p,exports,drafts,drafts,{j:drafts[j] for j in p['shared_start']},{})
    assert r['received']==dict(confirmed=72,primary=60,extra=12,slots_complete=3,complete=True)
    assert r['human']['shared_start_first_human_second_AI']['joint']['neither']==20
    assert r['human']['extra_check_descriptive'][FIELDS[0]]['complete_triples']==6
    assert r['human']['primary_vs_independent']['paired']==60

def test_out_of_slot_and_conflict():
    _,payload,links,_,objs=fixture()
    obj=deepcopy(objs[0])
    bad=next(k for k in objs[1]['records'] if k not in obj['records'])
    obj['records'][bad]=objs[1]['records'][bad]
    with pytest.raises(ValueError,match='Out-of-slot'):validated_exports([obj],payload,links)
    obj=deepcopy(objs[0])
    next(iter(obj['records'].values()))['values'][FIELDS[0]]='partial'
    with pytest.raises(ValueError,match='different confirmations'):validated_exports([obj,objs[0]],payload,links)
    obj['mode']='formal'
    with pytest.raises(ValueError,match='Wrong batch'):validated_exports([obj],payload,links)

def test_shared_change_decomposition():
    base={k:{'a':'0'} for k in range(5)}
    a=deepcopy(base);b=deepcopy(base)
    for k in [1,3,4]:a[k]['a']='1'
    for k in [2,3]:b[k]['a']='1'
    b[4]['a']='2'
    assert changes(base,a,b,['a'])['joint']==dict(neither=1,first_only=1,second_only=1,both_same=1,both_different=1)

def test_page_is_not_a_completed_submission():
    text=page_template()
    assert text.count('@@PACKET@@')==1 and 'confirmed:false' in text
    assert 'P.orders[slot].includes(id)' in text and '确认初评并继续' in text
    assert '复核 AI 的证据判断' in text and '请导出这 80 条' not in text

def test_selector_determinism_and_sign():
    ids=[4,3,5,0,1,2];scores=[3,4,2,10,8,6]
    sim=np.zeros((6,6));sim[0,3]=sim[3,0]=1
    picks=choose(ids,scores,sim,sim)
    assert picks['C']==[0,1,2,3,4] and picks['near']==picks['C'] and picks['diverse']==[0,1,2,3,5]
    assert choose(ids,[1]*6,np.zeros((6,6)),np.zeros((6,6)))['C']==list(range(5))
    assert all(len(v)==2 for v in choose([4,1],[1,2],np.eye(2),np.eye(2)).values())

def test_lexical_no_query_terms_and_screen_normalization():
    assert not lexical('Only word',['Only','Only word']).any()
    assert lexical('where',['town bridge','bridge school'])[0,1]>0
    assert lexical('人物',['河边码头','码头工人'])[0,1]>0
    v={'paragraphs':[{'paragraph_text':'Ｈello\n   world','title':'Example'}],
       'question_decomposition':[{'id':1}],'question':'WHEN?'}
    assert signatures(v)==({'1'},{'hello world'},{'example'},{'when?'})

def test_split_span_ceiling():
    chunks=[{'id':i,'spans':[{'pid':p} for p in pids]} for i,pids in enumerate([[1],[1,2],[3],[4],[5],[6]])]
    assert ceiling(chunks,list(range(1,7)),list(range(6)))==(6,5)
    assert ceiling(chunks,[1,2],[1])==(2,1)
    assert bootstrap({2:[.5],3:[-.5]})==[0.,0.]

def test_matched_intervention_preserves_slots():
    chunks=[{'id':i,'spans':[{'pid':i}],'bge_tokens':n} for i,n in enumerate([10,13,18,20,30,40,41,52])]
    rank={'picks':{'C':list(range(5))},'ids':list(range(8)),'logits':[9,8,4,5,3,2,1,0]}
    arms,status=controls(rank,chunks,{4,5})
    assert status=='paired' and arms['restore']==[0,1,5,3,4] and arms['sham']==[0,1,6,3,4]
    assert controls(rank,chunks,set(range(6)))[1]=='needs_more_than_five'
    assert controls(rank,chunks,{0,4})[1]=='already_complete'
    assert controls(rank,chunks,{5,6,7})[1]=='no_length_control'
    text=prompt('musique_new','test question',['one','two'])
    assert '[1] one' in text and 'gold' not in text and 'restore' not in text
    with pytest.raises(ValueError):prompt('quality','<|im_end|>',[])

def test_strict_scoring_and_sign():
    assert measure('The West, Coast.',['west coast'])==(1,1.)
    assert measure('red song',['song book','other'])==(0,.5)
    assert measure('near',['wrong','near'])==(1,1.)
    v={'answer':' A ','utf8_error':False,'stop':'end','prompt_tokens':7}
    assert score(v,'quality',{'answer':'A'})['em']==1
    assert score({**v,'answer':'A.'},'quality',{'answer':'A'})['em']==0
    assert not score({**v,'stop':'limit'},'quality',{'answer':'A'})['valid']
    assert sign_test(0,0)==1 and sign_test(6,0)==.03125

def test_local_correction_is_strict():
    from local_assisted_revision import parse
    card={'response':{'abstain':False,'citations':[{}]}}
    rec={'stop':'end','utf8_error':False,'answer':'["full","partial","partial","no","consistent"]'}
    assert parse(rec,card)[1] is None
    assert parse(dict(rec,stop='limit'),card)[1]=='incomplete'
    assert parse(dict(rec,answer='[]'),card)[1]=='shape'
    assert parse(dict(rec,answer=rec['answer'].replace('full','maybe')),card)[1]=='label'
    assert parse(dict(rec,answer='text '+rec['answer']),card)[1]=='json'

def test_option_routing_dedup_fallback_and_renumbering():
    from route_options import routing
    from prepare_option_dev import rotate,original
    ids=list(range(8));joint=list(reversed(ids))
    per={k:[int(x==j) for x in ids] for k,j in zip('ABCD',[1,1,5,6])}
    c,h,leaders=routing(ids,joint,per)
    assert c==[0,1,2,3,4] and h==[0,1,2,5,6] and len(set(leaders.values()))==3
    assert routing(ids,joint,{k:joint for k in 'ABCD'})[1]==c
    opts=dict(zip('ABCD',['one','two','three','four']))
    for j in range(4):
        for k in 'ABCD':assert rotate(opts,j)[k]==opts[original(k,j)]
    assert original('AB',0) is None and original('',2) is None

def test_rotations_are_one_unit():
    from score_options import stats
    ids=list(range(4))
    def results(chars):
        return stats(ids,{i:{'answer':c,'stop':'end','utf8_error':False,'prompt_tokens':99}
                          for i,c in enumerate(chars)},'A')
    assert results('ADCB')==dict(hits=4,original=1,valid=4,stable=True,tokens=396)
    assert results('AAAA')==dict(hits=1,original=1,valid=4,stable=False,tokens=396)
    assert results(['A','D','C','B.'])['valid']==3

def test_assisted_export_wrong_vector_confirms_nothing():
    _,payload,links,_,objs=fixture()
    row=next(iter(objs[0]['records'].values()))
    row['values'].pop('consistency')
    with pytest.raises(ValueError,match='Incomplete confirmed'):validated_exports(objs,payload,links)

def test_automatic_table_consistency():
    from verify_followup import verify_table
    from review_outcomes import compare
    defaults={'1':{'rating':'one'},'2':{'rating':'two'}}
    v=compare(defaults,defaults,['rating'])
    verify_table(v)
    v['field_agreements']=1
    with pytest.raises(ValueError,match='Pooled'):verify_table(v)

def test_synthetic_report_and_complete_archive_roundtrip(tmp_path,monkeypatch):
    import import_assisted_team as imp
    import local_assisted_revision as loc
    p,payload,links,draft,objs=fixture()
    p['overlap']=list(p['overlap'])
    shared={j:draft[j] for j in p['shared_start']}
    local=deepcopy(draft)
    local[next(iter(local))]['citation_entailment']='full'
    objs[0]['records'][next(iter(objs[0]['records']))]['note']='TEST_ONLY_DO_NOT_INCLUDE_RAW_NOTES'
    inputs=[]
    for i,obj in enumerate(objs):
        path=tmp_path/f'synthetic_{i}.json'
        path.write_text(json.dumps(obj),encoding='utf8')
        inputs.append(str(path))
    synthetic=tmp_path/'only-test'
    synthetic.mkdir()
    for artifact in ['plan.json','draft.lock.json','outputs.lock.json']:
        (synthetic/artifact).write_text('TEST ONLY',encoding='utf8')
    monkeypatch.setattr(imp,'packet',lambda:(payload,links,p))
    monkeypatch.setattr(imp,'verify_arms',lambda *_:(draft,draft,shared,{}))
    monkeypatch.setattr(imp,'ROOT',tmp_path)
    monkeypatch.setattr(imp,'BASE',synthetic)
    monkeypatch.setattr(imp,'PLAN',synthetic/'plan.json')
    monkeypatch.setattr(imp,'LOCK',synthetic/'draft.lock.json')
    monkeypatch.setattr(loc,'RUN',synthetic)
    monkeypatch.setattr(loc,'local_assessments',lambda *_:(local,{}))
    monkeypatch.setattr(sys,'argv',['test','--complete','--archive',*inputs[:2]])
    with pytest.raises(ValueError,match='Incomplete'):imp.main()
    assert not (synthetic/'human').exists()
    monkeypatch.setattr(sys,'argv',['test','--complete','--archive',*inputs])
    imp.main()
    imp.main()
    folders=list((synthetic/'human').iterdir())
    assert len(folders)==1
    text=(folders[0]/'组内复核对照.md').read_text(encoding='utf8')
    assert '72/72' in text and '59/60' in text and '20/20' in text
    assert 'TEST_ONLY_DO_NOT_INCLUDE_RAW_NOTES' not in text
    assert imp.read(folders[0]/'summary.json')['received']['extra']==12
