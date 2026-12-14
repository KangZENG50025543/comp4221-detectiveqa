"""Validate individual offline exports. Read only locked AI results, never fill a missing human."""
from pathlib import Path
import argparse
from collections import Counter
import datetime as dt
import hashlib
import json
from itertools import combinations
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_transport import ensure,read,sha,hash_obj
from study_design import SITE
from study_packets import make_packet,SLOTS,FILES
from prepare_study_reviews import SCALE,FIELDS
from review_outcomes import (ALL,REVIEW,ANNO,cases,compare,unchanged_or_new,original_scores,overlay)

TOP={'format','version','batch','mode','reviewer','stage','records','saved_utc'}
CATEGORIES={**SCALE,'consistency':{'consistent','inconsistent','unclear'}}
MEMBERS={'values','confirmed','note','pid','quote'}
DECISIONS={'unique','ambiguous','insufficient','flawed'}
INBOX=SITE/'human'


def unique_fields(pairs):
    r={}
    for k,v in pairs:
        ensure(k not in r,'Duplicate JSON key')
        r[k]=v
    return r


def checked_export(obj,payload,links):
    ensure(type(obj)==dict and set(obj)==TOP,'Unexpected export schema')
    ensure(obj['format']=='detectiveqa-individual-v1' and type(obj['version'])==int and
           obj['version']==payload['version'] and obj['batch']==payload['batch'] and
           obj['mode']==payload['mode'],'Wrong batch or mode')
    ensure(obj['reviewer'] in SLOTS,'Unknown participant slot')
    labels=obj['stage']=='labels'
    ensure(obj['stage']=='support' or (labels and obj['mode']=='formal'),'Wrong stage')
    ensure(type(obj['saved_utc'])==str and obj['saved_utc'].endswith('Z') and
           dt.datetime.fromisoformat(obj['saved_utc'][:-1]+'+00:00').utcoffset()==dt.timedelta(0),
           'Invalid export timestamp')
    records=obj['records']
    ensure(type(records)==dict and records.keys()<=links.keys(),'Unknown card')
    support,annotations={},{}
    for k,record in records.items():
        ensure(type(record)==dict and set(record)==MEMBERS,'Unexpected rating schema')
        confirmed=record['confirmed']
        ensure(type(confirmed) is bool and all(type(record[name]) is str for name in ['note','pid','quote'])
               and len(record['note'])<=1200 and len(record['quote'])<=800 and len(record['pid'])<=20,
               'Invalid confirmation or note')
        src=links[k]['source']
        card=payload['cards'][k]
        values=record['values']
        ensure(type(values)==dict and all(type(v)==str for v in values.values()),'Invalid judgments')
        if links[k]['kind']=='support':
            ensure(not record['pid'] and not record['quote'] and set(values)<=set(ALL),'Unexpected evidence edit')
            ensure(all(v in CATEGORIES[f] for f,v in values.items()),'Unknown rating')
            response=card['response']
            for f,target,truth in [('answer_support','not_applicable',response['abstain']),
                                   ('citation_entailment','no_citations',not response['citations'])]:
                if f in values:
                    ensure((values[f]==target)==truth,'Evidence or abstention mismatch')
            if confirmed:
                ensure(set(values)==set(ALL),'Incomplete confirmed rating')
                support[src]=values
        else:
            ensure(labels and set(values)<={'option','decision'},'Premature or malformed label record')
            if 'decision' in values:
                ensure(values['decision'] in DECISIONS,'Unknown decision')
            if 'option' in values:
                ensure(values.get('decision')=='unique' and values['option'] in card['options'],'Invalid option')
            if confirmed:
                ensure(record['note'].strip() and 'decision' in values,'Missing reannotation explanation')
                if values['decision']=='unique':
                    ensure('option' in values and record['quote'].strip() and
                           any(str(f['pid'])==record['pid'] and record['quote'] in f['text'] for f in card['evidence'][0]),
                           'A unique label needs an exact quotation at the visible paragraph')
                else:
                    ensure(not record['pid'] and not record['quote'] and 'option' not in values,'Nonunique label has option or quote')
                annotations[src]=values
    ensure(not labels or len(support)==payload['n'],'Unfinished support task before label stage')
    return support,annotations


def select_exports(inputs,payload,links):
    """Allow an earlier compatible backup and its extension, never choose between conflicting votes."""
    collected={}
    for obj in inputs:
        votes,labels=checked_export(obj,payload,links)
        r=obj['reviewer']
        if r in collected:
            old=collected[r]
            def extends(first,second):
                return all(second['records'].get(k)==row for k,row in first['records'].items() if row['confirmed'])
            if extends(obj,old[0]):
                continue
            ensure(extends(old[0],obj),'Two different confirmations in slot '+r+'. Supply its final file only.')
        collected[r]=(obj,votes,labels)
    return collected


def three_raters(votes,field):
    """Nominal Fleiss kappa with three judgments per shared item, no imputation."""
    if set(votes)!=set(SLOTS):
        return {'complete_triples':0,'unanimity':None,'fleiss_kappa':None}
    shared=sorted(set.intersection(*(set(v) for v in votes.values())))
    if not shared:
        return {'complete_triples':0,'unanimity':None,'fleiss_kappa':None}
    marginals=Counter()
    unanimity=0
    matches=0
    for item in shared:
        labels=[v[item][field] for v in votes.values()]
        marginals.update(labels)
        unanimity+=len(set(labels))==1
        matches+=sum(a==b for a,b in combinations(labels,2))
    n=len(shared)
    observed=matches/(3*n)
    expected=sum((cnt/(3*n))**2 for cnt in marginals.values())
    return {'complete_triples':n,'unanimity':unanimity/n,'n_unanimous':unanimity,
            'pairwise_observed':observed,'chance_from_marginals':expected,
            'fleiss_kappa':None if expected==1 else (observed-expected)/(1-expected),
            'counts':dict(sorted(marginals.items()))}


def agreement(votes,ai,by_method):
    ratings={}
    if set(votes)==set(SLOTS):
        for k in sorted(set.intersection(*(set(x) for x in votes.values()))):
            consensus={}
            for f in ALL:
                v,n=Counter(x[k][f] for x in votes.values()).most_common(1)[0]
                if n>=2:consensus[f]=v
            ratings[k]=consensus
    out={}
    for method in ('all','A','B','C'):
        selected={k:d for k,d in ratings.items() if method=='all' or by_method[k]==method}
        out[method]={}
        for f in ALL:
            majority={k:d[f] for k,d in selected.items() if f in d}
            common=sorted(set(majority)&set(ai))
            out[method][f]={'majorities':len(majority),'three_way_split':len(selected)-len(majority),
                'majority_counts':dict(sorted(Counter(majority.values()).items())),'paired_ai':len(common),
                'agree_ai':sum(ai[k][f]==majority[k] for k in common)}
    return {'by_field':{f:three_raters(votes,f) for f in ALL},'majority':out,
            'ai_vs_individual':{slot:compare(ai,x) for slot,x in votes.items()}}


def label_comparison(human,ai,gold,answers):
    common=sorted(human.keys()&ai.keys())
    both=[k for k in common if human[k]['decision']==ai[k]['decision']=='unique']
    props={k:p['option'] for k,p in human.items() if p['decision']=='unique'}
    seen=set(human)
    return {'confirmed':len(human),'human_decisions':dict(Counter(p['decision'] for p in human.values())),
            'same_decision':sum(human[k]['decision']==ai[k]['decision'] for k in common),'paired':len(common),
            'both_unique':len(both),'agreed_option_when_both_unique':sum(human[k]['option']==ai[k]['option'] for k in both),
            'human_overlay':overlay({k:v for k,v in gold.items() if k in seen},
                                  {c:{k:v for k,v in a.items() if k in seen} for c,a in answers.items()},props),
            'ai_overlay_same_items':overlay({k:v for k,v in gold.items() if k in seen},
                                  {c:{k:v for k,v in a.items() if k in seen} for c,a in answers.items()},
                                  {k:ai[k]['option'] for k in common if ai[k]['decision']=='unique'})}


def confirmed_majority(people):
    """Only use complete triples. An option needs two unique votes for that exact option."""
    out={}
    if set(people)!=set(SLOTS):return out
    for k in sorted(set.intersection(*(set(x) for x in people.values()))):
        pairs=Counter((x[k]['decision'],x[k].get('option')) for x in people.values())
        (decision,option),n=pairs.most_common(1)[0]
        if n>=2:
            out[k]={'decision':decision,**({'option':option} if option else {})}
    return out


def change_profile(initial, human, ai):
    shared=sorted(initial.keys()&human.keys()&ai.keys())
    def classify(k):
        baseline=tuple(initial[k][f] for f in FIELDS)
        a=tuple(ai[k][f] for f in FIELDS)
        h=tuple(human[k][f] for f in FIELDS)
        if a==h:return 'neither' if a==baseline else 'same_change'
        if h==baseline:return 'ai_only'
        if a==baseline:return 'human_only'
        return 'different_changes'
    return {'common':len(shared),'four_field_changes':dict(Counter(map(classify,shared))),
            'human_vs_draft':compare(human,initial,FIELDS),'human_vs_ai_correction':compare(human,ai,FIELDS),
            'including_consistency':compare(human,ai)}


def analyze_import(mode,people,links):
    votes={r:v[1] for r,v in people.items()}
    labels={r:v[2] for r,v in people.items() if v[2]}
    method={d['source']:d['condition'] for d in links.values() if d['kind']=='support'}
    ai={k:r['prediction'] for k,r in cases(REVIEW['formal' if mode=='formal' else 'correction']).items() if not r['issues']}
    n=len(method)
    out={'mode':mode,'planned_answers_per_slot':n,'support_confirmed':{r:len(v) for r,v in votes.items()},
         'distinct_slots':len(votes),'missing_slots':sorted(set(SLOTS)-set(votes)),
         'notes':'Review numbers denote self-selected participant slots. Identity and independent completion must be confirmed by the team. AI agreement measures concordance, not ground truth.'}
    if mode=='formal':
        out['all_support_received']=len(votes)==3 and all(len(v)==n for v in votes.values())
        out['formal_support']=agreement(votes,ai,method)
        out['additional_annotation']=None
        if labels:
            a=cases(ANNO['formal'],True)
            ai_label={k:x['prediction'] for k,x in a.items() if not x['issues']}
            gold,answers=original_scores('formal',a)
            groups={r:label_comparison(h,ai_label,gold,answers) for r,h in labels.items()}
            majority=confirmed_majority(labels)
            agreement_labels=three_raters(labels,'decision')
            majority_options={k:d['option'] for k,d in majority.items() if d['decision']=='unique'}
            out['additional_annotation']={'individual':groups,'decision_agreement':agreement_labels,
                'three_reviewer_majority':label_comparison(majority,ai_label,gold,answers) if majority else None,
                'same_twenty_sensitivity':overlay(gold,answers,majority_options) if agreement_labels['complete_triples']==20 else None,
                'rule':'Only a majority for the same unique letter can trigger an optional overlay. Other original keys remain. Participants may remember answers from stage one. Source keys never change.'}
    else:
        draft={k:r['prediction'] for k,r in cases(REVIEW['draft']).items() if not r['issues']}
        out['assisted']={r:change_profile(draft,h,ai) for r,h in votes.items()}
        out['limits']='Shared Flash suggestions. Each slot is compared separately. No independence claim or formal human kappa.'
    return out


def ingest(mode,paths,archive=False):
    payload,links=make_packet(mode)
    ensure(paths,'Specify at least one export')
    by_hash={}
    for p in paths:
        ensure(p.suffix.lower()=='.json' and p.is_file() and p.stat().st_size<=2_500_000,'Expected an offline JSON export')
        raw=p.read_bytes()
        by_hash[hashlib.sha256(raw).hexdigest()]=raw
    inputs=[json.loads(by_hash[h].decode('utf-8-sig'),object_pairs_hook=unique_fields) for h in sorted(by_hash)]
    people=select_exports(inputs,payload,links)
    result=analyze_import(mode,people,links)
    result['batch']=payload['batch']
    result['archive_digests']=sorted(by_hash)
    tag=hash_obj({'files':sorted(by_hash),'analysis':sha(Path(__file__))})[:16]
    if archive:
        originals=INBOX/'originals'
        originals.mkdir(exist_ok=True,parents=True)
        for h,b in by_hash.items():
            path=originals/(h+'.json')
            if not path.exists():
                with path.open('xb') as fp:fp.write(b)
            ensure(sha(path)==h,'Archived file mismatch')
        folder=INBOX/(mode+'_'+tag)
        folder.mkdir(exist_ok=True)
        unchanged_or_new(folder/'summary.json',result)
        unchanged_or_new(folder/'private_links.json',links)
        print('Local analysis:',folder)
    print(json.dumps({k:result[k] for k in ['mode','support_confirmed','missing_slots']},ensure_ascii=False))
    if mode=='formal':
        print('All 3 x 60 received:',result['all_support_received'])
        print('Supplementary confirmed:',{r:len(x[2]) for r,x in people.items()})
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=FILES)
    cli.add_argument('files',nargs='+',type=Path)
    cli.add_argument('--archive',action='store_true',help='Save verified originals and group summary privately on D.')
    args=cli.parse_args()
    ingest(args.mode,args.files,args.archive)
