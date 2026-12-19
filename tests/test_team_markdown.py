"""Synthetic Markdown checks only. No real judgments are generated."""
import sys
from pathlib import Path
from zipfile import ZipFile
import pytest
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import import_assisted_team as imp
from assisted_allocation import assignment,FIELDS
from team_markdown import CONFIRM,document,parse_markdown,build
from test_followup_20261215 import fixture

def samples():
    plan,p,links,drafts,old=fixture()
    for k,a in p['cards'].items():
        a.update(question='TEST ONLY '+k,options=dict(zip('ABCD',['TEST-A','TEST-B','TEST-C','TEST-D'])),
                 evidence=[[{'text':'TEST ONLY [source] *evidence*','pid':7}]],draft={**drafts[k],'note':'TEST NOTE','check':'TEST PROMPT'},
                 response={'answer':'B','abstain':False,'brief_reason':'TEST','citations':[{'pid':7,'quote':'TEST ONLY'}]})
    return plan,p,links,drafts,old

def parse(raw,p):
    return parse_markdown(raw,p,'2000-01-01T00:00:00Z')

def test_not_marked_means_missing_and_preserves_individual_work(tmp_path):
    _,p,links,_,_=samples()
    folder=tmp_path/'test'
    path=tmp_path/'batch.zip'
    build(p,folder,path)
    with ZipFile(path) as z:
        assert sorted(z.namelist())==['R1.md','R2.md','R3.md']
        for name in z.namelist():
            assert z.read(name)==(folder/name).read_bytes()
            raw=z.read(name).decode()
            assert raw.count(CONFIRM)==24
            assert parse(raw,p)['records']=={}
    f=folder/'R2.md'
    f.write_text(f.read_text(encoding='utf8').replace(CONFIRM,'- [X] 五项都同意',1),encoding='utf8')
    with pytest.raises(ValueError,match='覆盖'):build(p,folder,path)
    assert '[X]' in f.read_text(encoding='utf8')

def test_can_confirm_or_change_one_or_more_fields_without_other_marks():
    _,p,links,drafts,_=samples()
    text=document(p,'R2')
    k1,k2,k3=p['orders']['R2'][:3]
    text=text.replace('[ ] 部分','[x] 部分',1).replace('[ ] 矛盾','[√] 矛盾',1)
    before,after=text.split('## 第02条',1)
    text=before+'## 第02条'+after.replace(CONFIRM,'* [X] 五项都同意',1)
    x=parse('\ufeff'+text.replace('\n','\r\n'),p)
    votes=imp.validated_exports([x],p,links)['R2'][1]
    assert votes=={k1:{**drafts[k1],'answer_support':'partial','consistency':'inconsistent'},k2:drafts[k2]}
    assert k3 not in votes

@pytest.mark.parametrize('err', ['both','double','badmark','slot','quote','cut'])
def test_reject_mistakes(err):
    _,p,_,_,_=samples()
    t=document(p,'R1')
    if err=='both':t=t.replace(CONFIRM,'- [x] 五项都同意',1).replace('[ ] 部分','[x] 部分',1)
    if err=='double':t=t.replace('[ ] 部分','[x] 部分',1).replace('[ ] 不支持','[x] 不支持',1)
    if err=='badmark':t=t.replace('[ ] 部分','[?] 部分',1)
    if err=='slot':t=t.replace('# R1','# R2',1)
    if err=='quote':t=t.replace('第 7 段','第 8 段',1)
    if err=='cut':t=t[:-33]
    with pytest.raises(ValueError):parse(t,p)

def test_full_mixed_and_legacy_compatibility(tmp_path,monkeypatch):
    from import_assisted_team import summary
    import local_assisted_revision as loc
    plan,p,links,drafts,old=samples()
    pro={k:drafts[k] for k in plan['shared_start']}
    raw=[]
    for s in ('R1','R2','R3'):
        f=tmp_path/f'{s} (1).md'
        f.write_text(document(p,s).replace(CONFIRM,'- [x] 五项都同意'),encoding='utf8')
        raw.append(f)
    prior=tmp_path/'backup.json'
    prior.write_text(json.dumps(old[0]),encoding='utf8')
    for files in [raw,[prior,*raw[1:]],[*raw,prior]]:
        votes=imp.validated_exports(imp.load_exports(files,p),p,links)
        r=summary(plan,votes,drafts,drafts,pro,{})
        assert r['received']==dict(confirmed=72,primary=60,extra=12,slots_complete=3,complete=True)
    run=tmp_path/'synthetic'
    run.mkdir()
    for f in ('plan.json','draft.lock.json','outputs.lock.json'):(run/f).write_text('TEST ONLY')
    monkeypatch.setattr(imp,'packet',lambda:(p,links,plan))
    monkeypatch.setattr(imp,'verify_arms',lambda *_:(drafts,drafts,pro,{}))
    monkeypatch.setattr(imp,'ROOT',tmp_path)
    monkeypatch.setattr(imp,'BASE',run)
    monkeypatch.setattr(imp,'PLAN',run/'plan.json')
    monkeypatch.setattr(imp,'LOCK',run/'draft.lock.json')
    monkeypatch.setattr(loc,'RUN',run)
    monkeypatch.setattr(loc,'local_assessments',lambda *_:(drafts,{}))
    monkeypatch.setattr(sys,'argv',['test','--complete','--archive',*map(str,raw)])
    imp.main()
    folder,=list((run/'human').iterdir())
    assert set(f.read_bytes() for f in (folder/'markdown').glob('*.md'))==set(f.read_bytes() for f in raw)
    assert '72/72' in (folder/'组内复核对照.md').read_text(encoding='utf8')
