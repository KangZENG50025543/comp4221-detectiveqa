"""Reconstruct the 20 x three masked items from the frozen test sample, without loading answer keys."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_design import check_design,SITE,NAMES
from study_transport import locked,ensure,read,sha
from study_answer import response_errors


def formal_records():
    _,g=check_design()
    out,p,tasks,outputs=locked(NAMES['ordinary'])
    records=[]
    for t in tasks:
        m=t['meta']
        if m['qid'] not in g['review_ids'] or m['condition'] not in ('A','B','C'):continue
        data=json.loads(t['body']['messages'][1]['content'])
        record=outputs[t['id']]
        resp=record['parsed']
        issues=response_errors(t,record)
        meta=dict(m)
        meta['format_flags']=issues
        # One immutable response per request. Only the echoed opaque ID may be
        # rebound for display, never the answer, options, scores or rationale.
        if issues==['item_id must match item']:
            resp={**resp,'item_id':data['item_id']}
        elif issues:
            continue
        records.append((t['id'],meta,data,resp,None))
    ensure(len(records)<=60 and len({x[0] for x in records})==len(records),'Review sample')
    return records,[Path(__file__),SITE/'screen.json',SITE/'design.json',out/'responses.lock.json',out/'tasks.jsonl']
