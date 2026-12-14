"""Derive minimal reproduction targets and aggregate method diagnostics from private logs."""
from pathlib import Path
from collections import Counter
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_design import SITE,NAMES,check_design
from study_retrieve import formal_inputs
from study_transport import locked,hash_obj,read,sha,ensure,rows
from review_outcomes import unchanged_or_new
from replicate_retrieval import CONFIG


def main():
    d,g=check_design()
    s=read(SITE/'summary.json')
    assert all(sha(SITE/b)==h for b,h in read(SITE/'results.lock.json').items())
    _,_,ordinary,answers=locked(NAMES['ordinary'])
    _,_,explicit,_=locked(NAMES['evidence'])
    cfg={'settings':d['model_settings'],'dataset_revision':read(ROOT/'configs/protocol.json')['dataset_revision'],
        'excluded_exposed_books':g['excluded_exposed_books'],
        'ids_sha256':hash_obj(g['ids']),'input_sha256':hash_obj(formal_inputs(g)),
        'books_sha256':{str(b):hash_obj(read(ROOT/'data/processed/books'/f'{b}.json')) for b in g['books']},
        'assets_sha256':{x['path'].replace('\\','/'):x['sha256'] for group in read(ROOT/'reports/model_download_manifest.json') for x in group['files']},
        'ordinary_bodies_sha256':hash_obj({t['id']:t['body_sha256'] for t in ordinary}),
        'explicit_bodies_sha256':hash_obj({t['id']:t['body_sha256'] for t in explicit}),
        'coverage':s['coverage']}
    unchanged_or_new(CONFIG,cfg)
    public_keys=('frozen_utc','n','n_books','primary_estimand','primary_denominator','syntax','review_integrity',
        'human_analysis','november_boundary','pilot_provenance','interval','secondary','exploratory_annotation',
        'review','eligibility','model_settings','ordering','answer_prompt','api','model_change_policy','gold_isolation',
        'source_language','heldout_novel_target_deviation')
    summary={'design':{k:d[k] for k in public_keys},'design_sha256':sha(SITE/'design.json'),
        'design_file_hashes':{k:v for k,v in d['source_hashes'].items() if k.startswith(('scripts/','src/','configs/'))},
        'pilot_source_sha256':sha(SITE/'design_source_at_pilot.py'),
        'eligible':{k:g[k] for k in ['original_test_size','n','n_books','review_sampling','pairs_checked','largest_shingle_overlap']},
        'results':{k:s[k] for k in ('scored_utc','questions','novels','review_sample_questions','conditions','coverage',
        'accuracy_by_complete_coverage','usage','retrieval_runtime','mean_question_seconds','method_limits','human_ratings')}}
    summary['eligible'].update(earlier_questions=len(g['previously_seen_questions']),books_removed=len(g['excluded_exposed_books']),
        excluded=len(g['excluded_test_ids']),flagged_pairs=len(g['flagged_pairs']))
    items={(t['meta']['qid'],t['meta']['condition']):t for t in ordinary}
    scored={(t['qid'],t['condition']):t for t in rows(SITE/'scores.jsonl')}
    comparisons={}
    for a,b in ('CA','CB','BA'):
        same=[]
        for q in g['ids']:
            x,y=(items[q,m] for m in (a,b))
            u,v=(json.loads(t['body']['messages'][1]['content']) for t in (x,y))
            ensure(u.pop('item_id')!=v.pop('item_id'),'Identical opaque id')
            if u==v:
                rx,ry=[answers[t['id']]['parsed'] for t in (x,y)]
                same.append({'option_change':int(rx['answer']!=ry['answer']),
                    'correct_difference':scored[q,a]['correct']-scored[q,b]['correct'],
                    'reason_change':int(rx['brief_reason']!=ry['brief_reason'])})
        comparisons[a+'-'+b]=dict(matched_contexts=len(same),option_changes=sum(e['option_change'] for e in same),
            net_difference_on_matches=sum(e['correct_difference'] for e in same),reason_changes=sum(e['reason_change'] for e in same))
    summary['matched_inputs_except_opaque_id']=comparisons
    summary['review_sample_correct']={m:sum(scored[q,m]['correct'] for q in g['review_ids']) for m in 'ABC'}
    unchanged_or_new(ROOT/'reports/study_technical_20261214.json',summary)
    print('Verified reproduction targets',len(cfg['assets_sha256']),comparisons)


if __name__=='__main__':
    main()
