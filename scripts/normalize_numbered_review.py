"""Validate numbered team feedback and keep the original reply alongside a private receipt.

A repeated question is not a duplicate review. Keys always come from the
frozen order, even when the answer letter, citations and judgments coincide.
"""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
from team_markdown import NAMES,OPTIONS
from assisted_allocation import BASE,FIELDS
from build_fast_review import packet,SLOTS
from import_study_reviews import checked_export,unique_fields
from study_transport import ensure

SOURCE_FIELDS=('answer_support','reason_support','citation_entailment','question_issue','consistency')
SOURCE_MAP=dict(zip(SOURCE_FIELDS,FIELDS,strict=True))
SCHEMA={f:[NAMES[v] for v in values] for f,values in zip(SOURCE_FIELDS,OPTIONS,strict=True)}
VALUES={NAMES[v]:v for scale in OPTIONS for v in scale}
REQUIRED={'batch','reviewer','schema','items','summary','duplicate_pairs'}

def normalize(raw,payload,links,plan,stamp):
    ensure(type(raw)==dict and set(raw)==REQUIRED,'Unexpected reply format')
    slot=raw['reviewer']
    ensure(slot in SLOTS and raw['batch'] in (payload['batch'],payload['batch'][:16]),'Wrong slot or batch')
    ensure(raw['schema']==SCHEMA,'Rating labels changed')
    order=payload['orders'][slot]
    ensure(len(set(order))==len(order)==24,'Wrong study version')
    ensure(type(raw['items']) is list and len(raw['items'])==24,'Expected 24 explicit replies')
    records={};seen=set();changed={};questions=defaultdict(list)
    for row in raw['items']:
        ensure(type(row)==dict and set(row)=={'no','answer','initial','verdict','agree','mark','changes'},'Invalid row')
        i=row['no']
        ensure(type(i) is int and 1<=i<=24 and i not in seen,'Duplicate or invalid number')
        seen.add(i)
        key=order[i-1]
        card=payload['cards'][key]
        source=links[key]['source']
        ensure(source==plan['order'][slot][i-1],'Assignment drift')
        questions[plan['keys'][source]['qid']].append(i)
        ensure(row['answer']==card['response']['answer'],f'Item {i}: answer letter mismatch')
        initial={k:NAMES[card['draft'][f]] for k,f in SOURCE_MAP.items()}
        ensure(row['initial']==initial,f'Item {i}: initial ratings mismatch')
        v=row['verdict']
        ensure(type(v)==dict and set(v)==set(SOURCE_FIELDS) and
               all(v[k] in SCHEMA[k] for k in v),f'Item {i}: invalid verdict')
        delta={k for k in v if v[k]!=initial[k]}
        ensure(row['agree'] is (not delta) and row['mark']==('有不同意见' if delta else '五项都同意'),
               f'Item {i}: check mark contradicts verdict')
        ensure(type(row['changes']) is list and len(row['changes'])==len(delta),f'Item {i}: changed-field count')
        checked=set();notes=[]
        for c in row['changes']:
            ensure(type(c)==dict and set(c)=={'field','from','to','note'},f'Item {i}: change format')
            field=c['field']
            ensure(field in delta and field not in checked and c['from']==initial[field] and
                   c['to']==v[field] and isinstance(c['note'],str),f'Item {i}: change detail mismatch')
            checked.add(field)
            if c['note']:notes.append(c['note'])
        if delta:changed[i]=sorted(delta)
        records[key]={'confirmed':True,'values':{f:VALUES[v[k]] for k,f in SOURCE_MAP.items()},
                      'note':'\n'.join(notes),'pid':'','quote':''}
    check={'total':24,'agree':24-len(changed),'disagree':len(changed),'disagree_items':sorted(changed)}
    ensure(raw['summary']==check,'Summary differs from item verdicts')
    same_question=sorted(sorted(idx) for idx in questions.values() if len(idx)>1)
    pairs=raw['duplicate_pairs']
    ensure(type(pairs)==list and all(type(ab)==list and len(ab)==2 and all(type(i)==int for i in ab)
            for ab in pairs) and sorted(sorted(ab) for ab in pairs)==same_question,'Repeated-question list mismatch')
    export={'format':'detectiveqa-individual-v1','mode':payload['mode'],'version':payload['version'],
            'reviewer':slot,'batch':payload['batch'],'stage':'support','records':records,'saved_utc':stamp}
    votes,other=checked_export(export,payload,links)
    ensure(len(votes)==24 and not other,'Incomplete normalized results')
    stats={'slot':slot,'batch':payload['batch'],'summary':check,'changed_fields':sum(map(len,changed.values())),
        'primary_changes':sorted(i for i in changed if i<=20),'cross_check_changes':sorted(i for i in changed if i>20),
        'same_question_pairs':same_question,'unique_response_count':len(votes),
        'distinct_questions':len(questions),'role_by_number':'1–20 primary, 21–24 cross-check only',
        'identity':'As supplied by reviewer slot. File modification time does not establish the time of an individual judgment.'}
    return export,stats

def retain(path,content):
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        with path.open('xb') as f:f.write(content)
    ensure(path.read_bytes()==content,'A different existing file was preserved: '+path.name)

def ingest(source,save=False):
    payload,links,plan=packet()
    data=source.read_bytes()
    raw=json.loads(data.decode('utf-8-sig'),object_pairs_hook=unique_fields)
    stamp=datetime.fromtimestamp(source.stat().st_mtime,timezone.utc).isoformat().replace('+00:00','Z')
    result,stats=normalize(raw,payload,links,plan,stamp)
    if save:
        digest=hashlib.sha256(data).hexdigest()
        folder=BASE/'submitted'/result['reviewer']/digest
        dest=BASE/'inbox'/('dq_team_'+result['reviewer']+'_support_24_'+digest[:12]+'.json')
        def dump(o):return (json.dumps(o,ensure_ascii=False,indent=2)+'\n').encode('utf8')
        if dest.exists():
            prior=json.loads(dest.read_text(encoding='utf8'),object_pairs_hook=unique_fields)
            ensure({**prior,'saved_utc':stamp}==result,'Conflicting previous export')
            result=prior
            checked_export(prior,payload,links)
        encoded=dump(result)
        retain(folder/'source.txt',data)
        retain(folder/'receipt.json',dump({**stats,'source_sha256':digest,'normalized_sha256':hashlib.sha256(encoded).hexdigest(),
                                           'export_file':dest.name}))
        retain(dest,encoded)
        print('Saved',dest.relative_to(BASE))
    print(json.dumps(stats,ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--save',action='store_true')
    opts=parser.parse_args()
    ingest(opts.source,opts.save)
