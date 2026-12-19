"""Post-lock aggregate review analysis. No personal labels or source text are exported."""
import json
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from assisted_allocation import BASE,PLAN,FIELDS
from assisted_revision import LOCK
from build_fast_review import packet
from import_assisted_team import load_exports,validated_exports,ownership,summary,verify_arms,append_local
from local_assisted_revision import local_assessments
from study_design import SITE
from study_transport import read,rows,sha,ensure,hash_obj
from review_outcomes import unchanged_or_new
from study_score import paired
from verify_team_results import consistency

REPORT=ROOT/'reports/team_aggregate_20261219.json'
F='citation_entailment'

def summarize():
    page,links,plan=packet()
    files=sorted(f for f in (BASE/'inbox').iterdir() if f.suffix.lower() in ['.md','.json'])
    exports=validated_exports(load_exports(files,page),page,links)
    source={s:r[0] for s,r in exports.items()}
    dest=BASE/'human'/hash_obj(source)[:24]
    receipt=read(dest/'receipt.json')
    ensure(receipt['batch']==page['batch'] and receipt['plan']==sha(PLAN) and receipt['drafts']==sha(LOCK),'Design changed')
    for s,v in source.items():
        f=dest/(s+'.json')
        ensure(sha(f)==receipt['human_exports'][s] and read(f)==v,'Archived decisions do not match')
    ensure(sha(dest/'summary.json')==receipt['report'] and sha(dest/'组内复核对照.md')==receipt['chinese_summary'],'Unverified private summary')
    arms=verify_arms(page,links,plan)
    draft,cold,pro,problems=arms
    local,invalid=local_assessments(page,links)
    ensure(not problems and not invalid,'Incomplete AI assessment')
    s=append_local(summary(plan,exports,*arms),page,links,plan,exports,arms)
    ensure(s['received']['complete'] and s==read(dest/'summary.json'),'Incomplete or inconsistent review')
    votes={k:r[1] for k,r in exports.items()}
    primary=ownership(votes,plan)
    common=set.intersection(*(set(m) for m in votes.values()))
    ensure(common==set(plan['overlap']) and len(common)==6,'Overlap')
    ensure(sha(SITE/'scores.jsonl')==read(SITE/'results.lock.json')['scores.jsonl'],'Frozen scores changed')
    all_scores={r['id']:r for r in rows(SITE/'scores.jsonl')}
    scores={k:all_scores[v['source']] for k,v in plan['keys'].items()}
    ensure(len(scores)==len(primary)==60 and all(raw['valid'] and raw['n_citations'] and not raw['bad_quote'] and
        not raw['bad_pid'] and raw['condition']==plan['keys'][k]['condition'] and raw['qid']==plan['keys'][k]['qid']
        for k,raw in scores.items()),'Mismatched response or quote')
    def row(group):
        return {'n':len(group),'full':sum(v[F]=='full' for v in group.values()),
                'all_same_as_initial':sum(all(v[f]==draft[k][f] for f in FIELDS) for k,v in group.items()),
                'matching_fields':sum(v[f]==draft[k][f] for k,v in group.items() for f in FIELDS)}
    def selected(pool):return {k:pool[k] for k in plan['shared_start']}
    def at(k):return scores[k]['correct']
    def evidence_table(pop):
        return {label:{'n':sum(at(k)==int(target) for k in pop),
               'ratings':dict(Counter(primary[k][F] for k in pop if at(k)==int(target)))}
               for label,target in [('correct',True),('incorrect',False)]}
    agreed_all=sum(len({tuple(v[k][f] for f in FIELDS) for v in votes.values()})==1 for k in common)
    counts=defaultdict(Counter)
    for k,v in primary.items():
        c=counts[scores[k]['book']]
        c['responses']+=1;c['human_full']+=int(v[F]=='full');c['local_full']+=int(local[k][F]=='full')
        c['human_and_local_full']+=int(v[F]=='full' and local[k][F]=='full')
    compare=paired([(scores[k]['book'],int(local[k][F]=='full'),int(primary[k][F]=='full')) for k in primary],seed=422119)
    clean_compare={k:x for k,x in compare.items() if k not in ('novel_means','leave_one_novel_out')}
    groups=[dict(v) for v in sorted(counts.values(),key=lambda x:tuple(x.values()))]
    strict=[k for k,v in primary.items() if v[F]=='full' and v['answer_support']=='full' and v['explanation_support']=='full']
    trans=Counter((primary[k][F],local[k][F]) for k in primary)
    maj=dict(primary)
    for k in common:
        choices=Counter(r[k][F] for r in votes.values())
        win,n=choices.most_common(1)[0]
        if n>=2:maj[k]={**primary[k],F:win}
    human=s['human']
    pairs={}
    for name,key in [('local_all','all_available_first_human_second_local'),
                     ('local_matched','local_on_Pro_subset_first_human_second_local'),
                     ('pro_matched','shared_start_first_human_second_AI')]:
        obj=human[key]
        pairs[name]={'n':obj['paired'],'joint':obj['joint'],'same_vector':obj['agreement']['all_agree'],
                     'field_matches':{f:obj['agreement']['by_field'][f]['agree'] for f in FIELDS}}
    result={'status':'Completed, AI-assisted and method-masked. Responses are clustered within questions and novels. One primary per answer. No independent human-as-gold claim.',
        'received':s['received'],'metadata':{'questions':len({v['qid'] for v in scores.values()}),
        'distinct_books':len(counts),'verified_quotes':sum(v['n_citations']-v['bad_quote'] for v in scores.values()),
        'supplemented_blank_marks':2,'overlap':len(common),'amended_before_human_exports':True},
        'all':{k:row(g) for k,g in [('team',primary),('initial',draft),('local',local),('independent_Pro',cold)]},
        'matched':{k:row(selected(g)) for k,g in [('team',primary),('initial',draft),('local',local),('Pro_revision',pro),('independent_Pro',cold)]},
        'change_tables':pairs,'human_vs_independent_Pro':{k:human['primary_vs_independent'][k] for k in ('all_agree','field_agreements','paired','field_total')},
        'all_fields_unanimous_triples':agreed_all,'three_assisted_reviewers':human['extra_check_descriptive'],
        'support_by_correctness':evidence_table(primary),
        'by_method':{m:evidence_table([k for k in scores if scores[k]['condition']==m]) for m in 'ABC'},
        'citation_local_vs_human':[dict(human=a,local=b,n=n) for (a,b),n in sorted(trans.items())],
        'sensitivity':{'all_three_support_dimensions_full':len(strict),'also_correct':sum(at(k) for k in strict),
            'full_citation_after_majority_on_overlap_only':row(maj)['full'],
            'unsupported_answers_but_internally_consistent':sum(v['answer_support']=='none' and v['consistency']=='consistent' for v in primary.values()),
            'full_without_answer_full':sum(v[F]=='full' and v['answer_support']!='full' for v in primary.values()),
            'local_minus_team_full':clean_compare,'anonymous_book_counts':groups},
        'limits':['All human decisions began with an AI suggestion. Agreement is not judgment accuracy. Shared suggestions and a small overlap limit interrater interpretation.',
                  'The majority-on-overlap and joint three-dimension checks are post-hoc sensitivities only. No original rating or answer was changed.',
                  'Pro revision has one response per question. Only the matched subset compares both AI correction systems on the same inputs.']}
    consistency(result)
    return result

if __name__=='__main__':
    result=summarize()
    unchanged_or_new(REPORT,result)
    print('Complete',result['received'],result['metadata'])
    print('Local minus team',result['sensitivity']['local_minus_team_full'])
    print('Matched',result['matched'])
