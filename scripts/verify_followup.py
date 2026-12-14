"""Standard-library follow-up replay. Optional sampling audit uses the upstream dev files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selector_summary import summarize as selection
from reader_summary import summarize as reader
from option_summary import summarize as options
ROOT=Path(__file__).resolve().parents[1]

def check(ok,context):
    if not ok:raise ValueError(context)

def report(name):
    return json.loads((ROOT/'reports'/name).read_text(encoding='utf8'))

def verify_table(table):
    n=table['paired']
    check(table['field_total']==len(table['by_field'])*n and table['all_agree']<=n,'Comparison denominator')
    field_agree=0
    for f,v in table['by_field'].items():
        matrix=v['matrix']
        check(sum(item['n'] for item in matrix)==n,'Field denominator')
        value=sum(x['n'] for x in matrix if x['first']==x['second'])
        check(value==v['agree'] and value>=table['all_agree'],'Field count')
        field_agree+=value
    check(field_agree==table['field_agreements'],'Pooled field checks')

def verify_auto(obj):
    a=obj['analysis']
    check(a['agent_initial']==60 and a['independent_AI']==60 and a['local_AI_revision']==60 and a['AI_revision']==20,'AI arms')
    for k,v in a.items():
        if not isinstance(v,dict) or 'paired' not in v:continue
        if 'joint' in v:
            verify_table(v['agreement'])
            check(sum(v['joint'].values())==v['paired']==v['agreement']['paired'],'Shared starting point')
            check(v['joint']['neither']+v['joint']['both_same']==v['agreement']['all_agree'],'Joint agreement')
            for f,c in v['by_field'].items():
                check(sum(c.values())==v['paired'] and c['neither']+c['both_same']==v['agreement']['by_field'][f]['agree'],'Marginal agreement')
        else:verify_table(v)
    previous=report('ai_review_results_20261214.json')['usage']
    attempts=previous['project_attempts']+obj['additional_pro_attempts']
    estimate=previous['estimated_project_peak_cny']+obj['additional_pro_estimate_cny']
    check(attempts==788 and abs(estimate-8.84262212)<1e-8,'Ledger reconciliation')
    print('AI counts, change tables and ledger verified. No human observations in this file.')

def audit_sources(musique,quality):
    # Optional upstream check. Uses no paid API, checkpoint or private history.
    from selector_dev import screen
    from prepare_option_dev import balanced
    def load(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]
    def digest(x):return hashlib.sha256(str(x).encode()).hexdigest()
    info=json.loads((ROOT/'configs/followup_sources_20261215.json').read_text(encoding='utf8'))
    for name,p in [('musique',musique),('quality',quality)]:
        if not p:continue
        ds=info[name]
        check(hashlib.sha256(p.read_bytes()).hexdigest()==ds['file_sha256'],'Unexpected '+name+' dev file')
        raw=load(p)
        known=set(ds['prior'])
        if name=='musique':
            prior={'musique:'+x['id'] for x in raw if digest('musique:'+x['id']) in known}
            selected,excluded=screen(raw,prior)
            hashes=sorted(digest('musique:'+x['id']) for x in selected)
        else:
            prior={x['article_id'] for x in raw if digest(x['article_id']) in known}
            selected,excluded=balanced(raw,prior)
            hashes=sorted(digest('quality:'+q['question_unique_id']) for _,_,q in selected)
        check(len(prior)==len(known) and hashes==ds['sample'],'Fresh sample changed')
        print('Matched upstream development selection',name,len(hashes),'after prior exclusions',len(prior))

def verify():
    for name,fn in [('selector_dev',selection),('reader_dev',reader),('options_dev',options)]:
        result=report(name+'_20261215.json')
        check(fn(result['anonymous'])==result['summary'],'Result mismatch '+name)
        print('Recomputed',name,len(result['anonymous']),'rows')
    verify_auto(report('assisted_ai_20261215.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--musique',type=Path)
    p.add_argument('--quality',type=Path)
    args=p.parse_args()
    verify()
    if args.musique or args.quality:audit_sources(args.musique,args.quality)
