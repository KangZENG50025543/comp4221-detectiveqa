"""Compare the two corrections of the same four-field draft. No ground-truth assumption."""
from collections import Counter
from pathlib import Path
import sys
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_transport import read,sha,write,ensure,locked,utc
from prepare_study_reviews import FIELDS,NAMES,errors,OLD
from import_assisted_review import validate_export

def summarize(triples,fields=FIELDS):
    stats={}
    for field in fields:
        counts=Counter()
        confusion=Counter()
        for start,ai,human in triples:
            base=None if start is None else start[field]
            a,h=ai[field],human[field]
            counts['agree']+=int(a==h)
            if start is not None:
                counts['ai_changed']+=int(a!=base)
                counts['human_changed']+=int(h!=base)
                kind='unchanged' if a==h==base else 'ai_only' if a!=base==h else 'human_only' if h!=base==a else 'same_change' if a==h else 'different_changes'
                counts[kind]+=1
            confusion[a,h]+=1
        stats[field]={'compared':len(triples),'agreed':counts['agree'],
                      'agreement':counts['agree']/len(triples) if triples else None,
                      'matrix':[{'ai':x,'human':y,'n':n} for (x,y),n in sorted(confusion.items())]}
        if triples and triples[0][0] is not None:
            stats[field].update({k:counts[k] for k in ['ai_changed','human_changed','unchanged','ai_only','human_only','same_change','different_changes']})
    def same(x,y):return all(x[f]==y[f] for f in fields)
    return {'responses':len(triples),'all_fields_agree':sum(same(a,h) for _,a,h in triples),
            'paired_fields':len(triples)*len(fields),'field_agreements':sum(s['agreed'] for s in stats.values()),
            'responses_changed_by_ai':sum(not same(b,a) for b,a,h in triples) if triples and triples[0][0] is not None else None,
            'responses_changed_by_human':sum(not same(b,h) for b,a,h in triples) if triples and triples[0][0] is not None else None,
            'by_field':stats}


def compare():
    out,p,tasks,outputs=locked(NAMES['historical'])
    export=ROOT/'runs/human_verification_20261116_01/private/original_export.json'
    ensure(sha(export)==read(ROOT/'reports/human_verification_summary_20261116.json')['source_export_sha256'],'Human export changed')
    human=read(export)
    packet=OLD/'answer_review/assisted_20261111_02'
    suggestions=read(packet/'ai_suggestions.json')
    confirmed,_=validate_export(human,read(packet/'empty_verification_state.json'),suggestions,read(packet/'manifest.json'),sha(packet/'manifest.json'))
    ensure(confirmed['confirmed']==36 and len(tasks)==36,'Historical coverage')
    drafts={k['item_id']:k for k in suggestions['items']}
    strict=[]
    transport=[]
    private=[]
    invalid=[]
    for task in tasks:
        iid=task['meta']['source_id']
        base=json.loads(task['body']['messages'][1]['content'])['initial_review']
        ensure(all(drafts[iid][k]==base[k] for k in FIELDS) and base['note']==drafts[iid]['note']
               and base['check']==drafts[iid]['check_instruction'],'Different starting draft')
        rec=outputs[task['id']]
        h=human['items'][iid]['human_ratings']
        a=rec['parsed']
        flags=errors(task,rec)
        if flags:invalid.append({'item':iid,'reason':flags})
        if not flags:strict.append((base,a,h))
        if not flags or flags==['identity']:transport.append((base,a,h))
        private.append({'source':iid,'task':task['id'],'strict':not flags,
                        'fields':{f:[base[f],a.get(f) if isinstance(a,dict) else None,h[f]] for f in FIELDS}})
    report={'date':'2026-12-14','comparison':'Same AI suggestions independently revised by DeepSeek V4 Pro and previously completed joint AI-assisted human verification.',
            'unit':'36 historical responses on 12 development questions. Repeated fields and answers within question are correlated.',
            'model':p['model'],'n_human':36,'n_returned':len(outputs),'invalid_for_primary':invalid,
            'strict':summarize(strict),'sensitivity_by_locked_single_request':summarize(transport),
            'sensitivity_rule':'Only exact ID echo failures with unique local one-request, one-response binding are added. Raw output unchanged.',
            'human_record_sha256':sha(export),'initial_draft_sha256':sha(OLD/'answer_review/ai_assisted_draft_20261111.json'),
            'ai_protocol_sha256':sha(out/'protocol.json'),'ai_response_lock_sha256':sha(out/'responses.lock.json'),
            'limitations':['The two corrections share the original AI draft. The human branch is a joint verification, not independent human labeling.',
                           'Agreement does not measure either branch’s truth or the accuracy of dataset annotation. Only four fields existed in the original human export.',
                           'The AI reviser did not receive any final human reviews, answer keys, condition names or scores. The study designer knew the old outcomes.']}
    write(out/'private_comparison.json',private)
    write(ROOT/'reports/review_correction_comparison_20261214.json',report)
    for k in ('strict','sensitivity_by_locked_single_request'):
        print(k,{x:v for x,v in report[k].items() if x!='by_field'})
    print('fields',{f:[v['agreed'],v['ai_changed'],v['human_changed'],v['same_change']] for f,v in report['strict']['by_field'].items()})

if __name__=='__main__':compare()
