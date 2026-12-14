"""Post-lock AI review diagnostics. Never edit a reference, score or raw response."""
from pathlib import Path
from collections import Counter, defaultdict
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from study_transport import locked, ensure, rows, read, sha, write, totals, project_log
from study_design import SITE, NAMES, check_design
from prepare_annotation_check import ANNO, check_proposal
from prepare_study_reviews import NAMES as REVIEW, FIELDS, errors
from study_answer import response_errors
from study_score import technical

ALL = FIELDS + ('consistency',)


def unchanged_or_new(filename, value):
    if filename.exists():
        ensure(read(filename) == value, 'Refusing to replace a different analysis: '+filename.name)
    else:
        write(filename, value)


def cases(name, label_check=False):
    out, protocol, tasks, recs = locked(name)
    result = {}
    for t in tasks:
        m = t['meta']
        key = m['qid'] if label_check else m['source_id']
        ensure(key not in result, 'Duplicate question / answer')
        visible = json.loads(t['body']['messages'][1]['content'])
        rec = recs[t['id']]
        issues = (check_proposal if label_check else errors)(t, rec)
        result[key] = dict(meta=m, shown=visible, prediction=rec['parsed'], issues=issues, rid=t['id'])
    return result


def compare(a, b, fields=ALL):
    common = sorted(a.keys() & b.keys())
    by = {}
    for f in fields:
        pairs = Counter((a[k][f], b[k][f]) for k in common)
        by[f] = {'agree':sum(n for (x,y), n in pairs.items() if x == y),
                 'matrix':[dict(first=x, second=y, n=n) for (x,y),n in sorted(pairs.items())]}
    return dict(paired=len(common), all_agree=sum(all(a[k][f] == b[k][f] for f in fields) for k in common),
                field_agreements=sum(x['agree'] for x in by.values()), field_total=len(fields)*len(common),
                by_field=by)


def validation(samples):
    return dict(tasks=len(samples), valid=sum(not r['issues'] for r in samples.values()),
                errors=dict(sorted(Counter(e for r in samples.values() for e in r['issues']).items())))


def ratings():
    init, correction, independent = [cases(REVIEW[k]) for k in ('draft','correction','formal')]
    ensure(set(init)==set(correction), 'Different corrections')
    for k in correction:
        x, y = init[k], correction[k]
        for f in ('question','options','evidence','response'):
            ensure(x['shown'][f] == y['shown'][f], 'Changed underlying record')
        shown = y['shown'].get('initial_review')
        ensure((shown is None and x['issues']) or
               (shown and all(shown[f] == x['prediction'][f] for f in ALL+('note','check'))), 'Changed draft')
    preds = lambda s:{k:r['prediction'] for k,r in s.items() if not r['issues']}
    a, b = preds(init), preds(correction)
    dev = {'input':validation(init), 'second_pass':validation(correction),
           'datasets_by_answer':dict(Counter(x['meta']['dataset'] for x in init.values())),
           'common_four':compare(a,b,FIELDS),'including_consistency':compare(a,b)}
    scores = {s['id']:s for s in rows(SITE/'scores.jsonl')}
    formal = {'planned':60, 'unreviewable':60-len(independent), **validation(independent), 'by_method':{}}
    ensure(len(independent) <= 60, 'Unexpected review count')
    for c in 'ABC':
        all_c = {k:v for k,v in independent.items() if v['meta']['condition']==c}
        valid = preds(all_c)
        for k,d in all_c.items():
            ensure(scores[k]['condition']==c and scores[k]['qid']==d['meta']['qid'], 'Detached review')
        counts = {f:dict(sorted(Counter(p[f] for p in valid.values()).items())) for f in ALL}
        joint = Counter((scores[k]['correct'],p['answer_support']) for k,p in valid.items())
        cite = [k for k in valid if scores[k]['n_citations'] and not scores[k]['bad_pid'] and not scores[k]['bad_quote']]
        formal['by_method'][c] = {
            **validation(all_c), 'counts':counts, 'all_citations_exact_nonempty':len(cite),
            'exact_and_full_entailment':sum(valid[k]['citation_entailment']=='full' for k in cite),
            'correct_with_full_support':joint[1,'full'],
            'correct':sum(scores[k]['correct'] for k in valid),
            'score_by_support':[dict(correct=a, support=b, n=n) for (a,b),n in sorted(joint.items())],
            'invalid_original_answer_in_review':sum(not scores[k]['valid'] for k in valid)}
    return {'dev':dev, 'formal':formal}


def original_scores(part, subset):
    gold_path = ROOT / ('data/restricted/test_gold.jsonl' if part=='formal' else 'data/restricted/dev_gold.jsonl')
    gold = {r['qid']:r['answer'] for r in rows(gold_path) if r['qid'] in subset}
    ensure(set(gold) == set(subset), 'Missing reference')
    if part=='formal':
        phases = ('ordinary','evidence')
        scored = rows(SITE/'scores.jsonl')
        conditions = 'ABCND'
    else:
        phases = ('pilot',)
        scored = rows(ROOT/'runs'/NAMES['pilot']/'derived_scores.jsonl')
        conditions = 'D'
    scores = {r['id']:r for r in scored}
    answers = defaultdict(dict)
    for phase in phases:
        out,_,ts,rs = locked(NAMES[phase])
        for t in ts:
            k, c = t['meta']['qid'], t['meta']['condition']
            if k not in subset or c not in conditions:
                continue
            rec = rs[t['id']]
            pred = None if response_errors(t,rec) else rec['parsed']['answer']
            score = scores[t['id']]
            ensure(score['correct']==int(pred==gold[k]) and score['qid']==k and score['condition']==c,
                   'Primary answer score differs from independent decode')
            ensure(k not in answers[c], 'Duplicate cell')
            answers[c][k] = pred
    ensure(all(set(answers[c])==set(subset) for c in conditions if c!='D'), 'Unpaired ABCN')
    return gold,answers


def overlay(gold, answers, proposed):
    ensure(all(k in gold and v in ('A','B','C','D') for k,v in proposed.items()), 'Bad overlay')
    table = {}
    for c, rs in sorted(answers.items()):
        both = Counter((v==gold[k], v==proposed.get(k, gold[k])) for k,v in rs.items())
        table[c] = {'n':len(rs), 'original':both[1,1]+both[1,0], 'overlay':both[1,1]+both[0,1],
                    'gain':both[0,1], 'loss':both[1,0]}
    return {'n_keys':len(gold), 'unique':len(proposed),
            'unique_agree':sum(v==gold[k] for k,v in proposed.items()),
            'alternative_keys':sum(v!=gold[k] for k,v in proposed.items()), 'regraded':table}


def annotations(part):
    data = cases(ANNO[part], True)
    all_q = set(read(SITE/'screen.json')['review_ids'] if part=='formal' else read(ROOT/'configs/split.json')['dev_ids'])
    ensure(set(data) <= all_q and len(all_q)==20, 'Wrong audit set')
    valid = {k:x['prediction'] for k,x in data.items() if not x['issues']}
    proposals = {k:v['option'] for k,v in valid.items() if v['decision']=='unique'}
    gold, answers = original_scores(part, all_q)
    return {'planned':len(all_q), 'over_length_skipped':len(all_q)-len(data), **validation(data),
            'radii':dict(sorted(Counter(str(x['meta']['radius']) for x in data.values()).items())),
            'decisions':dict(sorted(Counter(r['decision'] for r in valid.values()).items())),
            'notes_over_150':sum(len(r['note'])>150 for r in valid.values()),
            **overlay(gold, answers, proposals)}


def analyze():
    check_design()
    for f, digest in read(SITE/'results.lock.json').items():
        ensure(sha(SITE/f)==digest, 'Post-analysis received a changed test result')
    names = sorted(list(REVIEW.values())+list(ANNO.values())+list(NAMES.values()))
    out = [ROOT/'runs'/n for n in names]
    totals_by = {}
    ledger = rows(project_log())
    for name in sorted({r['run_name'] for r in ledger if r['event']=='reserved'}):
        n,cost = totals(ledger,name)
        totals_by[name] = {'attempts':n, 'peak_cny':round(cost,8)}
    n, cost = totals(ledger)
    tech = technical(out)
    ensure(n<=800 and cost<=300 and all(name in totals_by for name in names), 'Budget audit')
    historical = read(ROOT/'reports/review_correction_comparison_20261214.json')
    ensure(historical['ai_response_lock_sha256']==sha(ROOT/'runs'/REVIEW['historical']/'responses.lock.json'), 'Wrong legacy outputs')
    res = {'review':ratings(), 'annotation':{p:annotations(p) for p in ('dev','formal')},
           'legacy':{'strict':historical['strict'], 'locked_id_sensitivity':historical['sensitivity_by_locked_single_request']},
           'usage':{'project_attempts':n, 'estimated_project_peak_cny':round(cost,8),
                    'by_batch':totals_by, 'december':tech},
           'locks':{n:sha(ROOT/'runs'/n/'responses.lock.json') for n in names},
           'formal_lock':sha(SITE/'results.lock.json'),
           'limits':['Automated scoring uses original keys and remains unchanged.',
                     'AI-only regrading is a counterfactual on 20 questions per split. No model sees the reference answer.',
                     'The audit does use reference evidence locations. Alternatives can be wrong. Quotation checks only verify strings.',
                     'Pro and Flash come from the same provider. Agreement with another model or with a reviewer is descriptive.',
                     'Old human verification used a shared draft and a single joint export. The new human measurements are separate.']}
    unchanged_or_new(ROOT/'reports/ai_review_results_20261214.json',res)
    return res


if __name__=='__main__':
    r=analyze()
    print('Costs',r['usage']['project_attempts'],r['usage']['estimated_project_peak_cny'])
    for split,v in r['annotation'].items():print(split,v)
    print('Formal support',r['review']['formal'])
    print('Dev changes', {k:v['paired']-v['all_agree'] for k,v in r['review']['dev'].items() if 'paired' in v})
