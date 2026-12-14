"""Freeze the option-wise routing and answer-order robustness study. Development only."""
from pathlib import Path
import hashlib
import re
import json
import os
import unicodedata
from collections import Counter
from zipfile import ZipFile
from selector_dev import ROOT,SCOUT,DEST,CROSS,normal,read,rows,save_rows,ensure,sha,utc,write,verify,locked_ranks
from cross_dataset import validate_input
from study_transport import hash_obj

FOLDER=ROOT/'runs/option_dev_20261215'
FORMAT=FOLDER/'design.json'
INPUT=FOLDER/'ordinary.jsonl'
LABEL=FOLDER/'restricted_gold.jsonl'
QUALITY=SCOUT/'raw/quality/QuALITY.v1.0.1.htmlstripped.dev'
QHASH='99852d874994078e4b4112b71ceca4dd35aa3a24ff6d3a35c051be25295b4fef'
KEYS='ABCD'
ROTATION_RISK=re.compile(r'\b(?:all|none|both|two) of (?:the )?(?:above|below)\b|\b(?:option|choice)\s+\(?[a-d]\b|\b[a-d]\s*(?:&|and|or|,)\s*[a-d]\b',re.I)

def digest(item):return hashlib.sha256(('option-4221-v1:'+str(item)).encode()).hexdigest()

def balanced(entries,old_ids):
    books={};log=[]
    for r in entries:
        key=r['article_id']
        obj=books.setdefault(key,{'title':r['title'],'text':r['article'],'qs':[]})
        ensure((r['article'],r['title'])==(obj['text'],obj['title']),'Unstable article')
        obj['qs'].extend(r['questions'])
    ensure(set(books)>=old_ids and len(old_ids)==17 and len(books)==115,'Previous article boundary')
    ensure(len({normal(o['title']) for o in books.values()})==len({normal(o['text']) for o in books.values()})==len(books),'Repeated article')
    fresh=sorted(set(books)-old_ids,key=digest)
    chosen=[];seen=set()
    for i,k in enumerate(fresh):
        target=1-i%2
        b=books[k]
        used=False
        for q in sorted(b['qs'],key=lambda q:digest(q['question_unique_id'])):
            why=None
            if q['difficult']!=target:why='other_difficulty'
            elif ROTATION_RISK.search('\n'.join([q['question'],*q['options']])):why='potential_option_index_reference'
            elif normal(q['question']) in seen:why='repeated_prompt'
            elif used:why='another_question_selected'
            if not why:
                used=True
                chosen.append((k,b['text'],q))
                seen.add(normal(q['question']))
                why='selected'
            log.append({'article':k,'question_id':q['question_unique_id'],'reason':why})
        ensure(used,'No eligible item for the assigned article type')
    for k in sorted(old_ids):
        log.extend({'article':k,'question_id':q['question_unique_id'],'reason':'previous_article'} for q in books[k]['qs'])
    ensure(len(chosen)==98 and Counter(q['difficult'] for _,_,q in chosen)=={0:49,1:49},'Strata')
    return chosen,log

def rotate(options,j):
    return {c:options[KEYS[(k+j)%4]] for k,c in enumerate(KEYS)}

def original(letter,j):
    return KEYS[(KEYS.index(letter)+j)%4] if letter in tuple(KEYS) else None

def render_query(q,j):
    opts=rotate(q['options'],j)
    return q['question']+'\n'+'\n'.join(f'{k}. {opts[k]}' for k in KEYS)

def prepare():
    ensure(not FOLDER.exists(),'Do not overwrite a study')
    base=verify(True)
    ensure(sha(QUALITY)==QHASH,'Unrecognized source')
    with ZipFile(SCOUT/'raw/quality_official_v1.0.1.zip') as z:
        ensure(z.read(QUALITY.name)==QUALITY.read_bytes(),'Official archive content mismatch')
    exposure=read(SCOUT/'exposure_registry.json')['candidate_samples']
    prior={r['article_id'] for r in exposure if r['id'].startswith('quality:')}
    prior.update(q['article_id'] for q in read(CROSS/'manifest.json')['strata'] if 'article_id' in q)
    wanted,log=balanced(rows(QUALITY),prior)
    units=[];gold=[]
    for i,(article,text,q) in enumerate(wanted):
        qid='quality:'+q['question_unique_id']
        passages=[{'pid':n+1,'text':s} for n,s in enumerate(filter(None,(s.strip() for s in text.splitlines())))]
        v={'qid':qid,'dataset':'quality','source_split':'dev','group_id':article,'question':q['question'],
           'options':dict(zip(KEYS,q['options'],strict=True)),'paragraphs':passages}
        validate_input(v)
        ensure(len(set(map(normal,v['options'].values())))==4,'Repeated answer')
        units.append(v)
        ensure(q['gold_label'] in [1,2,3,4],'Invalid label')
        gold.append({'qid':qid,'answer':KEYS[q['gold_label']-1],'difficult':q['difficult']})
    dev=rows(ROOT/'data/processed/dev_inputs.jsonl')
    old=locked_ranks()
    ensure({q['qid'] for q in dev}=={v['qid'] for v in old if v['group']=='detectiveqa'} and len(dev)==20,'DQ dev boundary')
    labels={r['qid']:r for r in rows(ROOT/'data/restricted/dev_gold.jsonl')}
    for q in dev:
        ensure(not re.search(r'[A-DＡ-Ｄ]|(?:以上|上述|前[两二三]?者|后[两二三]?者)',''.join(q['options'].values())),'Referential option')
        units.append({'qid':q['qid'],'dataset':'detectiveqa','question':q['question'],'options':q['options'],'group_id':q['book_id']})
        gold.append({'qid':q['qid'],'answer':labels[q['qid']]['answer'],'difficult':None})
    ensure(len(set(q['qid'] for q in units))==len(units)==118,'Input population')
    FOLDER.mkdir()
    save_rows(INPUT,units)
    save_rows(LABEL,gold)
    save_rows(FOLDER/'selection.jsonl',log)
    # Other-story control uses a fixed circular shift by 49 distinct articles.
    controls={units[i]['qid']:units[(i+49)%98]['qid'] for i in range(98)}
    ensure(all(k!=v for k,v in controls.items()),'Control pairing collision')
    files=[Path(__file__),ROOT/'scripts/route_options.py',ROOT/'scripts/score_options.py',
           ROOT/'scripts/option_summary.py',ROOT/'scripts/offline_probe.py',ROOT/'scripts/prepare_local_reader.py',
           INPUT,FOLDER/'selection.jsonl',DEST/'retrieval/lock.json',DEST/'protocol.json']
    write(FORMAT,{
        'utc':utc(),'source':'QuALITY v1.0.1 htmlstripped development and DetectiveQA development. No test questions.',
        'quality_dev_sha256':sha(QUALITY),'prior_articles':sorted(prior),'screening':dict(Counter(x['reason'] for x in log)),
        'selection':'One item from each of 98 remaining QuALITY articles in SHA-256 order. Alternate 49 hard and 49 other. Exclude potential position references. All 20 original DQ dev items separately.',
        'C':'Dense shortlist, joint question + choices reranker, common top five. Original published order only.',
        'H':'Same dense pool. Rerank per option using question plus option text, retain the top block for each, deduplicate, fill to five from C rank. Original source order.',
        'U':'QuALITY only. Original five C blocks of a distinct selected article, paired by fixed shift. Descriptive only. Not a guarantee of irrelevance.',
        'N':'No passage. The same question and four options.',
        'rotation':'Hold retrieval fixed, present each of four cyclic orders to the same local reader. Remap output to original option. Count malformed outputs as errors. One question is one analysis unit.',
        'primary':'H minus C on 98 development articles. Mean of question-level accuracy differences across the four orders. Percentile paired bootstrap within two difficulty strata, 10000 draws, seed 4221. No score-based changes.',
        'secondary':'Original order accuracy, answer consistency across four orders, C minus N and U, difficulty strata, changed sets. Chinese dev is descriptive, with labelled evidence metrics. No ordinary retrieval uses gold. No evidence claims for QuALITY.',
        'controls':controls,'ordinary_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in files},'gold_sha256':sha(LABEL)})
    write(FOLDER/'design.lock.json',{'sha256':sha(FORMAT)})
    print('Option study locked',len(units),sha(FORMAT),read(FORMAT)['screening'],flush=True)

def design():
    ensure(sha(FORMAT)==read(FOLDER/'design.lock.json')['sha256'],'Changed design')
    d=read(FORMAT)
    ensure(all(sha(ROOT/p)==h for p,h in d['ordinary_sha256'].items()),'Changed code or input')
    return d

if __name__=='__main__':prepare()
