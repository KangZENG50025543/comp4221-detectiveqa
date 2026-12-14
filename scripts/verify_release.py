"""Cross-check source bytes, nonidentifying result tables and stated denominators offline."""
from pathlib import Path
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay_study import analyze, close, require, ROOT, DATA, EXPECTED

def digest(data):
    return hashlib.sha256(data).hexdigest()


def report(name):
    return json.loads((ROOT/'reports'/name).read_text(encoding='utf8'))


def verify_frozen(rel, expected):
    raw=(ROOT/rel).read_bytes()
    if digest(raw)==expected:
        return 'byte-exact'
    if rel=='src/answer_api.py':
        # The pre-existing Git blob was committed with LF and one less final blank line.
        require(b'\r' not in raw and raw.endswith(b'\n') and not raw.endswith(b'\n\n'),'Unexpected Git newline format')
        original=(raw+b'\n').replace(b'\n',b'\r\n')
        require(digest(original)==expected,'Historical file content changed')
        return 'verified historical CRLF and one final empty line'
    raise ValueError('Frozen file changed: '+rel)


def verify():
    tech=report('study_technical_20261214.json')
    audit=report('independent_audit_20261214.json')
    archive=report('ai_review_results_20261214.json')
    diag=report('rank_diagnostic_20261214.json')
    require(digest(DATA.read_bytes())==audit['masked_table_sha256'],'Unexpected masked table')
    require(digest(EXPECTED.read_bytes())==audit['replay_sha256'],'Unexpected replay reference')
    require(tech['design_sha256']==audit['design_sha256'],'Design identity')
    require(archive['formal_lock']==audit['results_lock_sha256'],'Different frozen scoring record')
    rels=tech['design_file_hashes']
    status={p:verify_frozen(p,h) for p,h in rels.items()}
    require(digest((ROOT/'scripts/snapshots/study_design_pilot_snapshot.py').read_bytes())==tech['pilot_source_sha256'],'Pilot source')
    replay=analyze(json.loads(DATA.read_text(encoding='utf8')))
    require(close(replay,json.loads(EXPECTED.read_text(encoding='utf8'))),'Paired score replay')
    for m,row in replay['hit'].items():
        measured=tech['results']['conditions'][m]
        require(measured['n']==replay['n'] and measured['correct']==row['correct'] and
                measured['total_prompt_tokens']==row['input_tokens'] and measured['total_completion_tokens']==row['output_tokens']
                and measured['citations']==row['citations'] and measured['bad_quote']==row['bad_quotes'],'Score check')
    require(replay['selection']['C']['selection_miss_within_five']==
            {'n':diag['C_feasible_missed'],'correct':diag['C_feasible_missed_correct']},'Rank audit denominators')
    require(sum(archive['review']['formal']['by_method'][m]['valid'] for m in 'ABC')==60,'Evaluation sample')
    legacy=archive['legacy']['strict']
    require(sum(x['agreed'] for x in legacy['by_field'].values())==legacy['field_agreements'],'Agreement')
    require(sum(b['attempts'] for b in archive['usage']['by_batch'].values())==archive['usage']['project_attempts'],'Attempt counts')
    require(close(sum(b['peak_cny'] for b in archive['usage']['by_batch'].values()),archive['usage']['estimated_project_peak_cny']),'Peak estimate')
    print('Verified',len(rels),'frozen source and configuration hashes plus the archived pilot source.')
    for file,result in status.items():
        if result!='byte-exact':print(file,result)
    print('Verified masked results, independent audit references, denominators and aggregate costs.')
    return status


if __name__=='__main__':verify()
