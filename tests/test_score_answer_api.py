"""Synthetic local fixtures only; no API or real reference access."""
import copy
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('score_answer_api', ROOT / 'scripts/score_answer_api.py')
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path
    run = root / 'runs' / 'synthetic'
    run.mkdir(parents=True)
    dump(run / 'protocol.json', {'synthetic': True})
    goldpath = root / 'gold.jsonl'
    goldpath.write_text('\n'.join(json.dumps({'qid': q, 'answer': 'B' if d != 'musique' else 'The red fox', 'aliases': ['fox red'] if d == 'musique' else []}) for q, d in [('s', 'detectiveqa'), ('d', 'musique')]), encoding='utf-8')
    protocol = {'gold_hashes': {'gold.jsonl': scorer.sha(goldpath)}}
    requests, items = [], {}
    for qid, dataset, phase in [('s', 'detectiveqa', 'smoke'), ('d', 'musique', 'development')]:
        for c in 'ABCN':
            rid = qid + c
            req = {'request_id': rid, 'request_sha256': 'synthetic', 'qid': qid, 'dataset': dataset, 'condition': c, 'phase': phase}
            requests.append(req)
            items[rid] = {'item_id': rid, 'options': {'A': 'one', 'B': 'two'} if dataset != 'musique' else None, 'evidence': [{'fragments': [{'pid': 1, 'text': 'Visible synthetic quote'}]}]}
            response = {'item_id': rid, 'answer': 'B' if dataset != 'musique' else 'fox red', 'abstain': False, 'evidence_sufficient': 'yes', 'citations': [{'pid': 1, 'quote': 'synthetic'}], 'brief_reason': ''}
            raw = {'model': 'synthetic-model', 'system_fingerprint': None, 'usage': {'prompt_tokens': 2}, 'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(response)}}]}
            dump(run / 'outputs' / (rid + '.json'), {'request_id': rid, 'request_sha256': 'synthetic', 'response_model': raw['model'], 'system_fingerprint': None, 'usage': raw['usage'], 'upper_estimate_cny': 0.1, 'errors': [], 'http_status': 200, 'parsed_response': response, 'raw_http_json': raw})
    def locks():
        for phase in ['smoke', 'development', 'all']:
            selected = [r for r in requests if phase == 'all' or r['phase'] == phase]
            dump(run / ('responses.lock.json' if phase == 'all' else phase + '.responses.lock.json'), {'phase': phase, 'compatibility_passed': True, 'protocol_sha256': scorer.sha(run / 'protocol.json'), 'output_hashes': {r['request_id'] + '.json': scorer.sha(run / 'outputs' / (r['request_id'] + '.json')) for r in selected}})
    locks()
    with patch.object(scorer, 'checked', return_value=(run, protocol, requests, items)):
        yield root, run, protocol, requests, items, locks


@pytest.mark.parametrize('damage', ['missing_lock', 'missing_output', 'extra_id', 'extra_lock_id', 'changed_raw', 'changed_gold', 'wrong_protocol', 'wrong_phase'])
def test_refuse_before_gold_parse(fixture, damage):
    root, run, protocol, reqs, items, locks = fixture
    lockpath = run / 'smoke.responses.lock.json'
    if damage == 'missing_lock': lockpath.unlink()
    elif damage == 'missing_output': (run / 'outputs/sA.json').unlink()
    elif damage == 'extra_id': dump(run / 'outputs/extra.json', {})
    elif damage == 'changed_raw': dump(run / 'outputs/sA.json', {'changed': True})
    elif damage == 'changed_gold': (root / 'gold.jsonl').write_bytes(b'changed')
    else:
        lock = scorer.read(lockpath)
        if damage == 'extra_lock_id': lock['output_hashes']['extra.json'] = '0' * 64
        if damage == 'wrong_protocol': lock['protocol_sha256'] = '0' * 64
        if damage == 'wrong_phase': lock['phase'] = 'development'
        dump(lockpath, lock)
    with patch.object(scorer, 'rows', side_effect=AssertionError('gold parsed too early')):
        with pytest.raises((ValueError, FileNotFoundError)):
            scorer.score(root, 'synthetic')
    assert not (run / 'score_smoke').exists()


def mutate(run, rid, fn):
    path = run / 'outputs' / (rid + '.json')
    out = scorer.read(path)
    fn(out)
    dump(path, out)


def test_errors_abstention_citations_and_pairing(fixture):
    root, run, _, _, _, locks = fixture
    mutate(run, 'sA', lambda out: out['errors'].append('synthetic failure'))
    def abstain(out):
        out['parsed_response'].update(answer=None, abstain=True)
        out['raw_http_json']['choices'][0]['message']['content'] = json.dumps(out['parsed_response'])
    mutate(run, 'sN', abstain)
    def badcite(out):
        out['parsed_response']['citations'] = [{'pid': 999, 'quote': 'absent'}]
        out['raw_http_json']['choices'][0]['message']['content'] = json.dumps(out['parsed_response'])
    mutate(run, 'sB', badcite)
    locks()
    result = scorer.score(root, 'synthetic')
    ds = result['datasets']['detectiveqa']
    assert ds['conditions']['A']['accuracy_or_em'] == 0
    assert ds['conditions']['N']['n'] == 1
    assert ds['conditions']['N']['coverage'] == 0
    assert ds['conditions']['B']['invalid_pid_count'] == 1
    assert ds['conditions']['C']['invalid_quote_count'] == 0
    assert ds['paired_C_minus_A']['improved'] == 1
    assert result['semantic_support'] is None
    with pytest.raises(FileExistsError): scorer.score(root, 'synthetic')


@pytest.mark.parametrize('phase,n', [('smoke', 4), ('development', 4), ('all', 8)])
def test_phase_exact_and_alias_scores(fixture, phase, n):
    root, run, _, _, _, _ = fixture
    result = scorer.score(root, 'synthetic', phase)
    assert result['outputs'] == n
    if phase != 'smoke':
        assert result['datasets']['musique']['conditions']['A']['mean_token_f1'] == 1
        assert result['datasets']['musique']['conditions']['A']['accuracy_or_em'] == 1


@pytest.mark.parametrize('failure', ['finish', 'parse', 'identity', 'empty_evidence', 'mc_inexact', 'mu_partial'])
def test_invalid_or_partial_actual_response(fixture, failure):
    root, run, _, _, items, locks = fixture
    rid = 'dA' if failure == 'mu_partial' else 'sA'
    def change(out):
        if failure == 'finish': out['raw_http_json']['choices'][0]['finish_reason'] = 'length'
        elif failure == 'parse': out['raw_http_json']['choices'][0]['message']['content'] = 'invalid'
        else:
            if failure == 'identity': out['parsed_response']['item_id'] = 'other'
            if failure == 'mc_inexact': out['parsed_response']['answer'] = 'b'
            if failure == 'mu_partial': out['parsed_response']['answer'] = 'red'
            out['raw_http_json']['choices'][0]['message']['content'] = json.dumps(out['parsed_response'])
    if failure == 'empty_evidence': items[rid]['evidence'] = []
    mutate(run, rid, change)
    locks()
    result = scorer.score(root, 'synthetic', 'development' if failure == 'mu_partial' else 'smoke')
    cond = result['datasets']['musique' if failure == 'mu_partial' else 'detectiveqa']['conditions']['A']
    assert cond['accuracy_or_em'] == 0
    if failure == 'mu_partial': assert cond['mean_token_f1'] == pytest.approx(2 / 3)


def test_all_gold_hashes_checked_before_any_gold_parse(fixture):
    root, run, protocol, _, _, _ = fixture
    second = root / 'second_gold.jsonl'
    second.write_text('not parsed', encoding='utf-8')
    protocol['gold_hashes']['second_gold.jsonl'] = '0' * 64
    with patch.object(scorer, 'rows', side_effect=AssertionError('gold parsed too early')):
        with pytest.raises(ValueError, match='Gold bytes changed'):
            scorer.score(root, 'synthetic')
    assert not (run / 'score_smoke').exists()


@pytest.mark.parametrize('response', [None, [], 'bad schema', {}, {'citations': 'invalid'}, {'citations': [None, [], 1, 'bad']}])
def test_malformed_response_schema_scores_zero_without_crash(fixture, response):
    root, run, _, _, _, locks = fixture
    def malformed(out):
        out['parsed_response'] = response
        out['raw_http_json']['choices'][0]['message']['content'] = json.dumps(response)
    mutate(run, 'sA', malformed)
    locks()
    with patch.object(scorer, 'answer_scores', wraps=scorer.answer_scores) as score_mock:
        result = scorer.score(root, 'synthetic')
    assert score_mock.call_count == 3
    condition = result['datasets']['detectiveqa']['conditions']['A']
    assert condition['n'] == 1
    assert condition['accuracy_or_em'] == 0
    assert condition['invalid_outputs'] == 1
    assert condition['coverage'] == 0
