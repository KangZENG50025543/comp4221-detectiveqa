"""Strict, local import of assisted review exports; never modifies source artifacts."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from build_assisted_review import FIELDS, OPTIONS, load_draft
from summarize_answer_support import verify_metrics


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys(value, expected):
    return isinstance(value, dict) and set(value) == set(expected)


def timestamp(value):
    require(isinstance(value, str), 'Missing timestamp')
    try:
        result = datetime.fromisoformat(value.replace('Z', '+00:00'))
        require(result.tzinfo is not None, 'Timestamp needs timezone')
        return result
    except (ValueError, TypeError) as exc:
        raise ValueError('Invalid timestamp') from exc


def ratings(value):
    return keys(value, FIELDS) and all(value[f] in OPTIONS[f] for f in FIELDS)


def validate_export(data, template, suggestions, manifest, manifest_hash):
    require(keys(data, list(template) + ['counts', 'ai_suggestions']), 'Unknown or missing export fields')
    for field in ('schema_version', 'review_mode', 'reviewer_role', 'independent_blind_review', 'ai_draft_sha256'):
        require(type(data[field]) is type(template[field]) and data[field] == template[field], 'Export metadata mismatch: ' + field)
    require(data['packet_manifest_sha256'] == manifest_hash == template['packet_manifest_sha256'], 'Manifest hash mismatch')
    require(data['ai_draft_sha256'] == manifest['ai_draft_sha256'], 'Draft hash mismatch')
    require(data['ai_suggestions'] == suggestions, 'AI suggestions changed')
    require(isinstance(data['reviewer'], str), 'Invalid exporter')
    exported = timestamp(data['exported_utc'])
    require(keys(data['items'], manifest['items']) and len(data['items']) == 36 and len(set(manifest['items'])) == 36, 'Expected exact 36 item IDs')
    proposals = {p['item_id']: {f:p[f] for f in FIELDS} for p in suggestions['items']}
    counts = Counter(confirmed=0, uncertain=0, pending=0)
    actors = set()
    for iid, row in data['items'].items():
        require(keys(row, template['items'][iid]), 'Unknown or missing item fields: ' + iid)
        require(row['decision'] in (None, 'accepted', 'corrected', 'uncertain') and ratings(row['draft_ratings']) and isinstance(row['human_note'], str) and isinstance(row['history'], list), 'Invalid item: ' + iid)
        prior_time = None
        for event in row['history']:
            require(keys(event, ['action','at','actor','ratings','note']), 'Unknown history fields')
            require(event['action'] in ('accepted','corrected','uncertain','retracted','edited_after_decision') and ratings(event['ratings']) and isinstance(event['note'], str), 'Invalid history event')
            require(isinstance(event['actor'], str) and bool(event['actor'].strip()) or event['actor'] is None and event['action'] == 'edited_after_decision', 'Invalid history actor')
            at = timestamp(event['at'])
            require(at <= exported and (prior_time is None or at >= prior_time), 'History time order invalid')
            prior_time = at
            if event['actor']:
                actors.add(event['actor'])
            if event['action'] in ('accepted','corrected'):
                require((event['action'] == 'accepted') == (event['ratings'] == proposals[iid]), 'Historical decision mismatch')
        done = row['decision'] in ('accepted','corrected')
        if done:
            require(ratings(row['human_ratings']) and row['human_ratings'] == row['draft_ratings'], 'Final ratings mismatch')
            require((row['decision'] == 'accepted') == (row['human_ratings'] == proposals[iid]), 'Final decision mismatch')
            require(isinstance(row['confirmed_by'], str) and bool(row['confirmed_by'].strip()), 'Missing confirmer')
            confirmed = timestamp(row['confirmed_at'])
            require(bool(row['history']), 'Missing confirmation history')
            last = row['history'][-1]
            require(last['action'] == row['decision'] and last['actor'] == row['confirmed_by'] and last['ratings'] == row['human_ratings'] and last['note'] == row['human_note'], 'Last confirmation differs from final state')
            # The page calls Date twice synchronously, once for state and once for history.
            require(0 <= (timestamp(last['at']) - confirmed).total_seconds() <= 1, 'Confirmation timestamp differs from history')
            counts['confirmed'] += 1
        else:
            require(all(row[f] is None for f in ('human_ratings','confirmed_at','confirmed_by')), 'Unconfirmed item contains final judgment')
            if row['decision'] == 'uncertain':
                require(bool(row['history']) and row['history'][-1]['action'] == 'uncertain', 'Missing uncertainty history')
                counts['uncertain'] += 1
            else:
                require(not row['history'] or row['history'][-1]['action'] in ('retracted','edited_after_decision'), 'Missing retraction after confirmation')
                counts['pending'] += 1
    require(keys(data['counts'], counts) and all(type(data['counts'][k]) is int and data['counts'][k] == counts[k] for k in counts), 'Export counts mismatch')
    status = 'verified' if counts['confirmed'] == 36 and data['reviewer'].strip() else 'needs_discussion' if counts['uncertain'] else 'in_progress' if counts['confirmed'] or any(r['human_note'] or r['history'] for r in data['items'].values()) else 'not_started'
    require(data['status'] == status, 'Export status inconsistent with validated state')
    return dict(counts), actors


def summarize(data, metrics, counts, actors):
    require(len(metrics) == 36 and {m['item_id'] for m in metrics} == set(data['items']), 'Metrics item mismatch')
    changes = []
    proposals = {p['item_id']:p for p in data['ai_suggestions']['items']}
    for iid, row in data['items'].items():
        if row['human_ratings']:
            diff = {f:{'ai':proposals[iid][f], 'human':row['human_ratings'][f]} for f in FIELDS if row['human_ratings'][f] != proposals[iid][f]}
            if diff:
                changes.append({'item_id':iid, 'fields':diff})
    groups = []
    for dataset in sorted({m['dataset'] for m in metrics}):
        for condition in sorted({m['condition'] for m in metrics}):
            rows = [m for m in metrics if m['dataset'] == dataset and m['condition'] == condition]
            support, cross, issue = Counter(), Counter(), Counter()
            for m in rows:
                rating = data['items'][m['item_id']]['human_ratings']
                if rating:
                    support[rating['answer_support']] += 1
                    cross[(rating['answer_support'], m['exact_match'])] += 1
                    issue[rating['possible_question_issue']] += 1
            groups.append({'dataset':dataset,'condition':condition,'n':len(rows),'answered':sum(m['answered'] for m in rows),'abstained':sum(m['abstained'] for m in rows),'accuracy_or_em_among_answered':sum(m['exact_match'] for m in rows if m['answered'])/sum(m['answered'] for m in rows) if any(m['answered'] for m in rows) else None,'correct_or_em_sum':sum(m['exact_match'] for m in rows),'accuracy_or_em_all':sum(m['exact_match'] for m in rows)/len(rows),'human_answer_support':dict(support),'question_issue_flags':dict(issue),'support_accuracy_cross_table':[{'answer_support':s,'exact_match':em,'count':n} for (s,em),n in sorted(cross.items())]})
    return {'schema_version':1,'review_mode':'ai_assisted_human_verification','question_count':12,'item_count':36,'validated_counts':counts,'accepted':sum(r['decision']=='accepted' for r in data['items'].values()),'corrected':len(changes),'items_with_final_notes':sum(bool(r['human_note'].strip()) for r in data['items'].values()),'changed_rating_fields':sum(len(c['fields']) for c in changes),'changes':changes,'groups':groups,'provenance':{'collaboration':'User reports joint group review; export records operator identifiers only.','recorded_operator_count':len(actors),'independent_blind_review':False,'independent_interrater_agreement':None},'denominators':{'all_items':36,'all_questions':12,'abstained_items':sum(m['abstained'] for m in metrics),'answer_support_not_applicable_excluded_from_full_support':True},'limitations':['Small fixed diagnostic sample; descriptive results only.','Existing exact-match metrics and reference answers preserved; human support does not replace answer correctness.','No independent two-reviewer agreement can be inferred.']}


def import_review(source, run, packet, output, report):
    require(not output.exists() and not report.exists(), 'Refuse to overwrite existing import or report')
    manifest = read(packet/'manifest.json')
    template = read(packet/'empty_verification_state.json')
    suggestions = read(packet/'ai_suggestions.json')
    draft_path = run/'answer_review/ai_assisted_draft_20261111.json'
    load_draft(run, draft_path)
    require(sha(draft_path) == manifest['ai_draft_sha256'], 'Original draft hash mismatch')
    require(sha(run/'responses.lock.json') == manifest['response_lock_sha256'] and sha(run/'answer_review/manifest.json') == manifest['prior_review_manifest_sha256'], 'Source lock mismatch')
    draft = read(draft_path)
    require(suggestions == {'reviewer_type':'AI','requested_model':draft['requested_model'],'items':draft['items']}, 'Packet suggestions differ from draft')
    require(manifest['question_count'] == 12 and manifest['item_count'] == 36 and manifest['initial_human_confirmations'] == 0 and manifest['independent_blind_review'] is False, 'Unexpected packet design')
    data = read(source)
    counts, actors = validate_export(data, template, suggestions, manifest, sha(packet/'manifest.json'))
    metrics = [json.loads(line) for line in (run/'answer_metrics.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    verify_metrics(run, metrics)
    key = {r['item_id']:r for r in read(run/'condition_key.json')}
    require(len(key)==36 and all(all(m[f]==key[m['item_id']][f] for f in ('dataset','condition','qid')) for m in metrics), 'Metrics/key mismatch')
    summary = summarize(data, metrics, counts, actors)
    summary['overall_human_ratings'] = {f:dict(Counter(r['human_ratings'][f] for r in data['items'].values() if r['human_ratings'])) for f in FIELDS}
    summary['question_issue_items'] = [{'item_id':i,'flag':r['human_ratings']['possible_question_issue']} for i,r in data['items'].items() if r['human_ratings'] and r['human_ratings']['possible_question_issue'] != 'no']
    summary['source_export_sha256'] = sha(source)
    summary['source_artifact_sha256'] = {name:sha(run/name) for name in ('responses.lock.json','condition_key.json','answer_metrics.jsonl')}
    output.mkdir(parents=True)
    private = output/'private'
    private.mkdir()
    (private/'original_export.json').write_bytes(Path(source).read_bytes())
    require(sha(private/'original_export.json')==summary['source_export_sha256'], 'Copy mismatch')
    (private/'final_notes.json').write_text(json.dumps({i:r['human_note'] for i,r in data['items'].items() if r['human_note'].strip()},ensure_ascii=False,indent=2),encoding='utf-8')
    for target in (output/'summary.json',report):
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/answer_diagnostic_dev_20261111_01')
    parser.add_argument('--packet',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/human_verification_20261116_01')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/human_verification_summary_20261116.json')
    args=parser.parse_args()
    result=import_review(args.source,args.run,args.packet or args.run/'answer_review/assisted_20261111_02',args.output,args.report)
    print(json.dumps({k:result[k] for k in ('validated_counts','accepted','corrected','items_with_final_notes','changed_rating_fields')}))
