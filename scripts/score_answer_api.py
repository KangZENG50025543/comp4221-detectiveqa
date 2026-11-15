"""Score immutable, complete API response phases; never send model requests."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from answer_api import checked, sha, read, rows, under, write, utc
from answer_diagnostic import validate_response, answer_scores, citation_checks


def verify_outputs(run, protocol, requests, phase):
    selected = [r for r in requests if phase == 'all' or r['phase'] == phase]
    if not selected:
        raise ValueError('Empty phase')
    allnames = {r['request_id'] + '.json' for r in requests}
    expected = {r['request_id'] + '.json' for r in selected}
    lockpath = run / ('responses.lock.json' if phase == 'all' else phase + '.responses.lock.json')
    lock = read(lockpath)
    if lock.get('protocol_sha256') != sha(run / 'protocol.json'):
        raise ValueError('Response protocol hash mismatch')
    if phase != 'all' and (lock.get('phase') != phase or lock.get('compatibility_passed') is not True):
        raise ValueError('Phase compatibility lock mismatch')
    hashes = lock.get('output_hashes')
    if not isinstance(hashes, dict) or set(hashes) != expected:
        raise ValueError('Response lock request set mismatch')
    actual = {p.name for p in (run / 'outputs').iterdir() if p.is_file()}
    if actual - allnames or not expected.issubset(actual):
        raise ValueError('Output request set mismatch')
    if any(not p.is_file() for p in (run / 'outputs').iterdir()):
        raise ValueError('Unexpected output entry')
    for name, digest in hashes.items():
        if sha(under(run / 'outputs', name)) != digest:
            raise ValueError('Response bytes changed')
    # Verify every reference file before parsing even the first reference row.
    for name, digest in protocol['gold_hashes'].items():
        if sha(under(run.parents[1], name)) != digest:
            raise ValueError('Gold bytes changed')
    return selected, lockpath


def score(root, run_name, phase='smoke'):
    if phase not in ('smoke', 'development', 'all'):
        raise ValueError('Invalid phase')
    root = Path(root)
    run, protocol, requests, items = checked(root, run_name)
    dest = run / ('score_' + phase)
    if dest.exists():
        raise FileExistsError('Scoring directory exists; refusing overwrite')
    selected, lockpath = verify_outputs(run, protocol, requests, phase)
    gold = {}
    for name in protocol['gold_hashes']:
        for row in rows(under(root, name)):
            if row['qid'] in gold:
                raise ValueError('Duplicate gold identity')
            gold[row['qid']] = row
    metrics, outputs = [], []
    for req in selected:
        rid = req['request_id']
        item = items[rid]
        out = read(run / 'outputs' / (rid + '.json'))
        if out.get('request_id') != rid or out.get('request_sha256') != req['request_sha256']:
            raise ValueError('Output request identity mismatch')
        response = out.get('parsed_response')
        schema_errors = validate_response(response, item)
        errors = list(out.get('errors') or []) + schema_errors
        raw = out.get('raw_http_json')
        try:
            choice = raw['choices'][0]
            if out.get('http_status') != 200 or choice.get('finish_reason') != 'stop':
                errors.append('HTTP or finish failure')
            if json.loads(choice['message']['content']) != response:
                errors.append('Parsed response differs from raw content')
            if out.get('response_model') != raw.get('model') or out.get('system_fingerprint') != raw.get('system_fingerprint') or out.get('usage') != raw.get('usage'):
                errors.append('Raw response metadata mismatch')
        except (KeyError, IndexError, TypeError, ValueError):
            errors.append('Raw response parse failure')
        refs = gold[req['qid']]
        values = {'exact_match': 0.0, 'token_f1': 0.0}
        if not schema_errors:
            values = answer_scores(response, [refs['answer']] + refs.get('aliases', []), item.get('options'))
        valid = not errors
        cited = citation_checks(response, item)
        metrics.append({'request_id': rid, 'qid': req['qid'], 'dataset': req['dataset'], 'condition': req['condition'], 'phase': req['phase'],
                        'schema_valid': not schema_errors, 'valid_output': valid, 'error_count': len(errors),
                        'answered': bool(valid and not response['abstain']), 'abstained': bool(valid and response['abstain']),
                        'exact_match': values['exact_match'] if valid else 0.0,
                        'token_f1': (values['token_f1'] if valid else 0.0) if req['dataset'] == 'musique' else None,
                        'citation_checks': cited, 'semantic_support': None})
        outputs.append(out)
    datasets = {}
    for dataset in sorted({r['dataset'] for r in metrics}):
        subset = [r for r in metrics if r['dataset'] == dataset]
        conditions = {}
        for condition in sorted({r['condition'] for r in subset}):
            group = [r for r in subset if r['condition'] == condition]
            n = len(group)
            answered = [r for r in group if r['answered']]
            conditions[condition] = {'n': n, 'correct': sum(r['exact_match'] for r in group), 'accuracy_or_em': sum(r['exact_match'] for r in group) / n,
                'mean_token_f1': sum(r['token_f1'] for r in group) / n if dataset == 'musique' else None,
                'answered': len(answered), 'coverage': len(answered) / n, 'abstained': sum(r['abstained'] for r in group),
                'invalid_outputs': sum(not r['valid_output'] for r in group),
                'accuracy_or_em_among_answered': sum(r['exact_match'] for r in answered) / len(answered) if answered else None,
                **{key: sum(r['citation_checks'][key] for r in group) for key in ('citation_count', 'invalid_pid_count', 'invalid_quote_count')}}
        pairs = {}
        for r in subset:
            pairs.setdefault(r['qid'], {})[r['condition']] = r
        if any(set(v) != set('ABCN') for v in pairs.values()):
            raise ValueError('Incomplete within-question condition pairing')
        delta = [v['C']['exact_match'] - v['A']['exact_match'] for v in pairs.values()]
        datasets[dataset] = {'conditions': conditions, 'paired_C_minus_A': {'n': len(delta), 'improved': sum(d > 0 for d in delta), 'tied': sum(d == 0 for d in delta), 'worsened': sum(d < 0 for d in delta), 'mean_accuracy_or_em_difference': sum(delta) / len(delta)}}
    usagekeys = sorted({k for o in outputs if isinstance(o.get('usage'), dict) for k, v in o['usage'].items() if type(v) is int})
    estimates = [o.get('upper_estimate_cny') for o in outputs]
    summary = {'scored_utc': utc(), 'phase': phase, 'outputs': len(metrics), 'questions': len({(r['dataset'], r['qid']) for r in metrics}), 'datasets': datasets,
        'response_models': sorted({o['response_model'] for o in outputs if isinstance(o.get('response_model'), str)}),
        'system_fingerprints': sorted({o['system_fingerprint'] for o in outputs if isinstance(o.get('system_fingerprint'), str)}),
        'missing_response_models': sum(o.get('response_model') is None for o in outputs),
        'missing_system_fingerprints': sum(o.get('system_fingerprint') is None for o in outputs),
        'usage_totals_reported_fields': {k: sum(o['usage'].get(k, 0) for o in outputs if isinstance(o.get('usage'), dict) and type(o['usage'].get(k)) is int) for k in usagekeys},
        'missing_usage': sum(not isinstance(o.get('usage'), dict) for o in outputs),
        'peak_rate_upper_estimate_cny_known_sum': sum(x for x in estimates if type(x) in (int, float)),
        'missing_upper_estimates': sum(x is None for x in estimates), 'estimate_is_actual_bill': False,
        'protocol_sha256': sha(run / 'protocol.json'), 'response_lock_sha256': sha(lockpath),
        'scoring_code_sha256': {str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__), ROOT / 'src/answer_diagnostic.py', ROOT / 'src/answer_api.py')},
        'semantic_support': None, 'human_ratings': None,
        'limitations': ['Only complete phases with the required compatibility response lock can be scored; failed or partial batches remain execution audit records and are not scored complete experiments.', 'Citation pid and quote presence do not establish semantic support.', 'Abstentions and invalid outputs count incorrect in the full denominator.', 'Development data are not independent heldout validation.', 'Reported model aliases and fingerprints are not proof of immutable checkpoints.', 'MuSiQue normalization is diagnostic, not a verified official scorer.']}
    dest.mkdir()
    with (dest / 'metrics.jsonl').open('x', encoding='utf-8') as f:
        for row in metrics:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    write(dest / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='api_development_20261116_01')
    parser.add_argument('--phase', choices=['smoke', 'development', 'all'], default='smoke')
    args = parser.parse_args()
    try:
        result = score(ROOT, args.run_name, args.phase)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, type(exc).__name__ + ': scoring refused; no scores published\n')
    print(json.dumps({k: result[k] for k in ('phase', 'outputs', 'questions', 'datasets')}, ensure_ascii=False))
