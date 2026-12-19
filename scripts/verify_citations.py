"""Replay the development experiments and check the aggregate team denominators."""
from collections import Counter
from pathlib import Path
import itertools,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_team_results import consistency
from scope_summary import summarize as scope
from quote_summary import summarize as readings
from single_summary import summarize as singles

ROOT=Path(__file__).resolve().parents[1]

def get(key):
    return json.loads((ROOT/'reports'/(key+'_20261219.json')).read_text(encoding='utf8'))

def check(c):
    if not c:raise ValueError('Inconsistent or incomplete release')

def verify():
    team=get('team_aggregate');consistency(team)
    print('Team decisions',team['received'],'By option correctness',team['support_by_correctness'])
    a,b,c,d=[get(k) for k in ('citation_scope','quote_reading','quote_singletons','quote_case')]
    for r,fn in [(a,scope),(b,readings),(c,singles)]:
        check(fn(r['anonymous'])==r['summary'])
    check(a['model_sha256']==b['model_sha256'])
    check(a['excluded_counts']=={'abstained':12} and a['invalid_unique']==0)
    check(b['invalid_selections']=={'rank':1})
    for cohort in ['detectiveqa','quality','musique_pilot','combined']:
        summary=b['summary']['archived_multi'] if cohort=='combined' else b['summary'][cohort]['all_minus_first']
        individual=c['summary']['archived'][cohort]
        check((individual['n'],individual['all'],individual['first'])==
              (summary['n'],summary['first_correct'],summary['second_correct']))
        check(individual['only_combined']+individual['first_missed_other_single_available']==summary['gain'])
        check(individual['all']-individual['only_combined']+individual['some_single_but_combined_wrong']==individual['any_single'])
        check(summary['n']==a['summary']['musique' if cohort=='musique_pilot' else cohort]['multi_vs_first_quoted']['paired'])
    for g,v in c['summary']['ranked'].items():
        s=b['summary'][g]['arms']
        check(s['rank']['correct']==v['all'] and s['one']['correct']==v['first'])
        check(s['rank']['n']-s['rank']['invalid']==v['n'])
    for label,size in [('source',2),('quote',3)]:
        sub=[t for t in d['conditions'] if t['form']==label]
        expected={p for n in range(1,size+1) for p in itertools.permutations(range(1,size+1),n)}
        check(len(sub)==len(expected) and {tuple(x['order']) for x in sub}==expected)
        print('Case',label,[(n,sum(t['correct'] for t in sub if len(t['order'])==n)) for n in range(1,size+1)])
    check(len(d['conditions'])==19)
    total=a['unique_prompts']+b['selector_runs']+b['reader_runs']+c['new_calls']+d['new_calls']
    check(total==1610)
    print('Background probe',a['summary']['combined']['background'])
    print('All vs first',b['summary']['archived_multi'])
    print('Post-hoc singletons',c['summary']['archived']['combined'])
    print('Three extracts',b['summary']['musique_new']['links_minus_rank'])
    print('Local computations',total)

if __name__=='__main__':verify()
