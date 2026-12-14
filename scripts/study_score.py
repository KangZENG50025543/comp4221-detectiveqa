"""Frozen formal scoring. Full denominator, document-clustered paired uncertainty, separate D."""
import sys
import json
from pathlib import Path
from collections import Counter,defaultdict
import statistics
import itertools
import random
from math import comb
import hashlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_design import check_design, SITE, NAMES, SEED,book_id
from study_retrieve import DEST,load_records,formal_inputs,select
from study_answer import response_errors,visible_blocks
from study_transport import read,rows,locked,write,ensure,utc,sha,save_rows
from detectiveqa import evidence_coverage
from answer_diagnostic import citation_checks

METRICS=['full_paragraph_recall','mean_paragraph_character_coverage','all_explicit_evidence_covered']


def mean(seq):
    seq=list(seq)
    return statistics.fmean(seq) if seq else None


def aggregate_cov(records):
    return {m:mean(r[m] for r in records) for m in METRICS}


def percentile(sorted_values,q):
    z=(len(sorted_values)-1)*q
    i=int(z)
    return sorted_values[i]+(z-i)*(sorted_values[min(i+1,len(sorted_values)-1)]-sorted_values[i])


def paired(vals,draws=10000,seed=SEED):
    # vals = (novel ID, C value, A value). One row per question.
    if not vals:return {'n':0,'mean':None,'cluster_95_percentile':None}
    by=defaultdict(list)
    for k,c,a in vals:by[k].append(c-a)
    keys=sorted(by)
    groups=[(sum(by[k]),len(by[k])) for k in keys]
    ds=[c-a for _,c,a in vals]
    rng=random.Random(seed)
    reps=[]
    if len(groups)>1:
        for _ in range(draws):
            sample=rng.choices(groups,k=len(groups))
            reps.append(sum(x for x,n in sample)/sum(n for x,n in sample))
    reps.sort()
    return {'n':len(vals),'novels':len(groups),'mean':mean(ds),'improved':sum(d>0 for d in ds),
            'tied':sum(d==0 for d in ds),'worsened':sum(d<0 for d in ds),
            'cluster_95_percentile':[percentile(reps,q) for q in (.025,.975)] if reps else None,
            'equal_novel_mean':mean(s/n for s,n in groups),
            'novel_means':{str(k):mean(by[k]) for k in keys},
            'leave_one_novel_out':{str(k):mean(d for b in keys if b!=k for d in by[b]) for k in keys}}


def technical(records):
    attempts=[read(p) for out in records for p in (out/'attempts').glob('*.json')]
    fields=('prompt_tokens','prompt_cache_hit_tokens','prompt_cache_miss_tokens','completion_tokens')
    return {'http_attempts':len(attempts),'known_peak_cost_cny':sum(r['peak_cny'] for r in attempts if r['peak_cny'] is not None),
            'missing_usage':sum(r['peak_cny'] is None for r in attempts),
            'actual_bill':None,'usage':{k:sum((r['usage'] or {}).get(k,0) for r in attempts) for k in fields},
            'models_fingerprints':dict(Counter(str(r['model'])+' / '+str(r['fingerprint']) for r in attempts)),
            'http_status_counts':dict(Counter(str(r['http_status']) for r in attempts))}


def score_item(task,record,gold):
    data=json.loads(task['body']['messages'][1]['content'])
    err=response_errors(task,record)
    r=record['parsed']
    cite=citation_checks(r,data)
    valid=not err
    return {'qid':task['meta']['qid'],'book':task['meta']['book'],'condition':task['meta']['condition'],
            'id':task['id'],'valid':valid,'errors':err,'correct':int(valid and r['answer']==gold['answer']),
            'declared_evidence':r.get('evidence_sufficient') if valid else None,
            'n_citations':cite['citation_count'],'bad_pid':cite['invalid_pid_count'],
            'bad_quote':cite['invalid_quote_count'],'citation_details':cite['citations'],
            'model':record['model'],'fingerprint':record['fingerprint'],
            'bge_tokens':task['meta']['bge_tokens'],'prompt_tokens':(record['usage'] or {}).get('prompt_tokens'),
            'completion_tokens':(record['usage'] or {}).get('completion_tokens'),
            'wall_seconds':record['elapsed_seconds'],'peak_cny':record['peak_cny'],
            'brief_over_150_characters':len(r['brief_reason'])>150 if valid else None,
            'over_three_citations':cite['citation_count']>3}


def summarize(seq):
    return {'n':len(seq),'correct':sum(r['correct'] for r in seq),'accuracy':mean(r['correct'] for r in seq),
            'invalid':sum(not r['valid'] for r in seq),'citations':sum(r['n_citations'] for r in seq),
            'bad_pid':sum(r['bad_pid'] for r in seq),'bad_quote':sum(r['bad_quote'] for r in seq),
            'over_three_citations':sum(r['over_three_citations'] for r in seq),
            'brief_over_150_characters':sum(bool(r['brief_over_150_characters']) for r in seq),
            'self_declared_sufficiency':dict(Counter(str(r['declared_evidence']) for r in seq)),
            'mean_handled_request_seconds':mean(r['wall_seconds'] for r in seq),
            'total_prompt_tokens':sum(r['prompt_tokens'] or 0 for r in seq),
            'total_completion_tokens':sum(r['completion_tokens'] or 0 for r in seq),
            'peak_cny_final_attempts_with_usage':sum(r['peak_cny'] or 0 for r in seq)}


def score_pilot():
    out,p,ts,recs=locked(NAMES['pilot'])
    gold={r['qid']:r for r in rows(ROOT/'data/restricted/dev_gold.jsonl')}
    scored=[score_item(t,recs[t['id']],gold[t['meta']['qid']]) for t in ts]
    summary={'phase':'forced-choice development compatibility and D coverage only',
             'conditions':{c:summarize([r for r in scored if r['condition']==c]) for c in 'ABCND'},
             'D_overflow':p['design']['D_overflow'],'usage':technical([out]),
             'response_lock_sha256':sha(out/'responses.lock.json'),
             'caution':'Only two development items had a forced ABCN comparison. Do not mix with November abstention-enabled answers or claim a before/after effect.'}
    save_rows(out/'derived_scores.jsonl',scored)
    write(out/'summary.json',summary)
    print({k:(v['n'],v['invalid']) for k,v in summary['conditions'].items()})


def score_formal():
    d,g=check_design()
    ordinary,_,ot,oo=locked(NAMES['ordinary'])
    evidence,ep,et,eo=locked(NAMES['evidence'])
    selected=load_records(g)
    qs=formal_inputs(g)
    planned={(i,c) for i in qs for c in 'ABCN'}
    over=ep['design']['D_overflow']
    expected_d={(i,'D') for i in qs if i not in {x['qid'] for x in over}}
    for ts,want in [(ot,planned),(et,expected_d)]:
        ensure(len(ts)==len(want) and {(t['meta']['qid'],t['meta']['condition']) for t in ts}==want,'Incomplete study conditions')
    # Main and D output sets have been committed and hash-checked before label parsing.
    refs=rows(ROOT/'data/restricted/test_gold.jsonl')
    gold={r['qid']:r for r in refs if r['qid'] in qs}
    ensure(set(gold)==set(qs) and sum(r['qid'] in qs for r in refs)==len(qs),'Reference identity mismatch')
    ranking={r['qid']:r for r in rows(DEST/'rankings.jsonl')}
    inputs={i:read(ROOT/f'data/processed/books/{i}.json') for i in g['books']}
    scores={}
    for t in ot+et:
        qid=t['meta']['qid']
        c=t['meta']['condition']
        rec=(eo if c=='D' else oo)[t['id']]
        data=json.loads(t['body']['messages'][1]['content'])
        q=qs[qid]
        ensure(data['question']==q['question'] and data['options']==q['options'],'Changed question')
        score=score_item(t,rec,gold[qid])
        if c=='D':
            fs=[f for block in data['evidence'] for f in block['fragments']]
            src={p['pid']:p['text'] for p in inputs[q['book_id']] if p['pid']<q['cutoff_exclusive']}
            ensure([f['pid'] for f in fs]==sorted(set(gold[qid]['gold_pids'])) and
                   all(f['text']==src[f['pid']] for f in fs),'D coverage mismatch')
        scores[qid,c]=score
    coverage=[]
    for i,q in qs.items():
        chunks=read(DEST/(i+'.json'))
        rank=ranking[i]
        top=rank['dense_top50']
        ensure(len(set(top))==min(len(chunks),50),'Candidate count')
        sets={'pool10':top[:10],'pool50':top,'A':sorted(top[:5]),
              'B':select(top[:10],rank['B_scores']),'C':select(top,rank['C_scores'])}
        for method,ids in sets.items():
            blocks=[chunks[j] for j in ids]
            if method in 'ABC':
                ensure(selected[i,method]['ids']==ids,'Reranking does not reproduce')
                target=next(t for t in ot if t['id']==scores[i,method]['id'])
                visible=json.loads(target['body']['messages'][1]['content'])['evidence']
                ensure(visible_blocks(q,blocks)==visible,'Presented text mismatch')
            m=evidence_coverage(blocks,gold[i]['gold_pids'],inputs[q['book_id']])
            coverage.append({'qid':i,'book':q['book_id'],'method':method,**{k:m[k] for k in METRICS}})
            if method in 'ABC':scores[i,method].update({k:m[k] for k in METRICS})
    vals=list(scores.values())
    conditions={c:summarize([s for s in vals if s['condition']==c]) for c in 'ABCND'}
    pairs={}
    for c,a in [('C','A'),('C','B'),('B','A'),('A','N'),('D','C')]:
        ids=[i for i in qs if (i,c) in scores and (i,a) in scores]
        pairs[c+'-'+a]=paired([(book_id(i),scores[i,c]['correct'],scores[i,a]['correct']) for i in ids])
    stable=[i for i in qs if scores[i,'C']['fingerprint'] and
            all(scores[i,'C'][f]==scores[i,'A'][f] for f in ['model','fingerprint'])]
    time=read(DEST/'timing.json')
    stratified={}
    for c in 'ABC':
        stratified[c]={}
        for v in (True,False):
            seq=[r for r in vals if r['condition']==c and r['all_explicit_evidence_covered']==v]
            stratified[c][str(v)]={'n':len(seq),'correct':sum(r['correct'] for r in seq),'accuracy':mean(r['correct'] for r in seq)}
    summary={'scope':'Locked, reduced Chinese DetectiveQA evaluation. Shared inputs before annotated reveal only.',
        'scored_utc':utc(),'questions':len(qs),'novels':len(g['books']),'review_sample_questions':len(g['review_ids']),
        'design_sha256':sha(SITE/'design.json'),'screen_sha256':sha(SITE/'screen.json'),
        'outputs_locks':{o.name:sha(o/'responses.lock.json') for o in (ordinary,evidence)},
        'conditions':conditions,'paired':pairs,'D_overflow':over,
        'equal_reported_fingerprint_C_A':paired([(book_id(i),scores[i,'C']['correct'],scores[i,'A']['correct']) for i in stable]),
        'coverage':{c:aggregate_cov([r for r in coverage if r['method']==c]) for c in ['pool10','pool50','A','B','C']},
        'by_book':{str(b):{c:summarize([r for r in vals if r['book']==b and r['condition']==c]) for c in 'ABCND'} for b in g['books']},
        'C_minus_A_coverage':{m:paired([(book_id(i),scores[i,'C'][m],scores[i,'A'][m]) for i in qs]) for m in METRICS},
        'accuracy_by_complete_coverage':stratified,'usage':technical([ordinary,evidence]),
        'retrieval_runtime':{k:time[k] for k in ('gpu','torch','cuda','start_to_finish_seconds','dense_peak_allocated_bytes','rerank_peak_allocated_bytes')},
        'mean_question_seconds':{k:mean(row[k] for row in time['per_question']) for k in ('chunking_and_dense_seconds','B_rerank_seconds','C_rerank_seconds')},
        'method_limits':['Only eight novel clusters. Bootstrap intervals are descriptive and can be unstable.',
            'C vs A combines the larger candidate pool and reranking. C vs B holds reranking constant.',
            'N forces a guess and is not proof of prior knowledge. D is a separate privileged-input diagnostic.',
            'Matching a passage or the original key does not prove the support of the explanation.',
            'Quote, citation-count and explanation-length issues are reported separately from structurally valid option scoring.',
            'No human ratings inferred or filled here. No outcome-based exclusions.'],
        'human_ratings':None}
    save_rows(SITE/'scores.jsonl',sorted(vals,key=lambda x:(x['qid'],x['condition'])))
    save_rows(SITE/'coverage.jsonl',coverage)
    write(SITE/'summary.json',summary)
    write(SITE/'results.lock.json',{path:sha(SITE/path) for path in ['summary.json','scores.jsonl','coverage.jsonl']})
    print(json.dumps({'n':len(qs),'by_condition':{k:[v['correct'],v['n'],v['invalid']] for k,v in conditions.items()},
                      'C-A':pairs['C-A'],'coverage':summary['coverage'],'cost':summary['usage']},ensure_ascii=False))


if __name__=='__main__':{'pilot':score_pilot,'formal':score_formal}[sys.argv[1]]()
