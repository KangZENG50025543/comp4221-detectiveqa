"""Independent, read-only local recheck of the December evidence and answer data.

Read from private frozen artifacts, rebuild verdicts from original HTTP replies and
span positions, and emit only manuscript statistics and an unlabeled outcome table.
Intentionally independent of study_score, study_transport and the original metrics.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from replay_study import DATA, EXPECTED, ROOT, analyze, close, require

STUDY=ROOT/'runs'/'detective_study_20261214'
R=STUDY/'retrieval'
PUBLIC=ROOT/'reports'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(files,base):
    for name,expected in files.items():
        require((base/name).resolve().is_relative_to(base) and digest(base/name)==expected, 'Changed '+name)


def read(f):
    return json.loads(f.read_text(encoding='utf8'))


def lines(f):
    return [json.loads(x) for x in f.read_text(encoding='utf8').splitlines() if x.strip()]


def keyed(seq,*keys):
    out={}
    for row in seq:
        ix=tuple(row[k] for k in keys) if len(keys)>1 else row[keys[0]]
        require(ix not in out,'Duplicate key')
        out[ix]=row
    return out


def preserve(f,obj):
    if f.exists():
        require(close(read(f),obj),'Different data already present: '+f.name)
    else:
        with f.open('x',encoding='utf8',newline='\n') as fp:
            json.dump(obj,fp,sort_keys=True,indent=2,allow_nan=False)
            fp.write('\n')


def spans_for_question(q,source,ranks,selections,clues):
    paragraphs={p:source[p] for p in range(1,q['cutoff_exclusive'])}
    chunks=read(R/(q['qid']+'.json'))
    require(all(p in paragraphs and paragraphs[p] for p in clues),'Bad reference')
    cursor=Counter()
    parts=defaultdict(set)
    packet={}
    for j,c in enumerate(chunks):
        require(j==c['id'] and 0<c['bge_tokens']<=512,'Block cap')
        fragments=[]
        for span in c['spans']:
            p,start,end=(span[x] for x in ('pid','start','end'))
            require(p in paragraphs and cursor[p]==start and start<end<=len(paragraphs[p]),'Gap, cutoff or overlap')
            cursor[p]=end
            parts[p].add(j)
            fragments.append({'pid':p,'start':start,'end':end,'text':paragraphs[p][start:end]})
        require(c['text']=='\n'.join(f"[{s['pid']}]"+s['text'] for s in fragments),'Wrong rendered text')
        packet[j]={'chunk_id':j,'fragments':fragments}
    require(dict(cursor)=={p:len(t) for p,t in paragraphs.items()},'Incomplete allowed prefix')
    # With non-overlap, a paragraph is completely visible iff all its blocks were sent.
    need=set.union(*(parts[p] for p in clues))
    top=ranks['dense_top50']
    require(len(top)==len(set(top))==min(50,len(chunks)) and set(top)<=set(packet),'Candidate membership')
    def order(ids,values):
        require(len(ids)==len(values) and all(math.isfinite(v) for v in values),'Bad reranker scores')
        by_id=dict(zip(ids,values))
        return sorted(ids,key=lambda j:(-by_id[j],j))
    require(top==order(top,ranks['dense_scores']),'Bad dense ranking')
    ids={'pool10':top[:10],'pool50':top,'A':sorted(top[:5])}
    for k,m in [(10,'B'),(50,'C')]:
        ids[m]=sorted(order(top[:k],ranks[m+'_scores'])[:5])
    for m in 'ABC':
        require(ids[m]==selections[q['qid'],m]['ids'],'Ranking mismatch')
    cover={m:sum(parts[p]<=set(visible) for p in clues) for m,visible in ids.items()}
    views={m:[packet[j] for j in ids[m]] for m in 'ABC'}
    views['D']=[{'chunk_id':j,'fragments':[dict(pid=p,start=0,end=len(source[p]),text=source[p])]}
                for j,p in enumerate(sorted(clues))]
    views['N']=[]
    return {'chunks':len(chunks),'required_blocks':len(need),'covered':cover,'clues':len(clues),
            'overlap_BC':len(set(ids['B'])&set(ids['C']))},views


def raw_by_cell(name,summary,design):
    out=ROOT/'runs'/name
    lock=read(out/'responses.lock.json')
    require(digest(out/'responses.lock.json')==summary['outputs_locks'][name],'Wrong response lock')
    require(digest(out/'protocol.json')==lock['protocol_sha256']==read(out/'inputs.lock.json')['protocol_sha256'],
            'Wrong protocol')
    protocol=read(out/'protocol.json')
    require(digest(out/'tasks.jsonl')==protocol['tasks_sha256'],'Modified tasks')
    check(lock['attempts'],out/'attempts')
    cells={}
    for task in lines(out/'tasks.jsonl'):
        uid=task['id']
        key=(task['meta']['qid'],task['meta']['condition'])
        require(key not in cells and key[1] in ('D' if name.startswith('explicit') else 'ABCN'),'Duplicate or misplaced cell')
        body=task['body']
        require(len(body['messages'])==2 and body['messages'][0]=={'role':'system','content':design['answer_prompt']}
                and body['messages'][1]['role']=='user','Prompt mismatch')
        require(body['model']=='deepseek-flash' and body['temperature']==0 and body['max_tokens']==512 and
                body['thinking']=={'type':'disabled'} and body['response_format']=={'type':'json_object'} and
                body['stream'] is False,'Generation settings')
        sent=json.loads(body['messages'][1]['content'])
        rec=read(out/'attempts'/lock['final'][uid])
        req_hash=hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        require(rec['id']==sent['item_id']==uid and rec['body_sha256']==req_hash==task['body_sha256']
                and rec['http_status']==200,'Request or HTTP binding')
        raw=rec['raw']
        choice,=raw['choices']
        answer=json.loads(choice['message']['content'])
        require(raw['model']==body['model'] and choice['finish_reason']=='stop' and rec['parsed']==answer,'Incomplete response')
        require(set(answer)=={'item_id','answer','abstain','brief_reason','citations','evidence_sufficient'}
                and answer['item_id']==uid and answer['abstain'] is False and answer['answer'] in ('A','B','C','D')
                and isinstance(answer['citations'],list) and answer['brief_reason'].strip()
                and answer['evidence_sufficient'] in ('yes','no','unclear'),'Malformed answer, investigate independently')
        cells[key]=(sent,answer,raw['usage'],uid)
    require(len(cells)==protocol['count']==len(lock['final'])==len(lock['attempts']),'Unexpected retries or omissions')
    return cells,lock['utc'],protocol['frozen_utc']


def verify():
    design=read(STUDY/'design.json')
    plan=read(STUDY/'screen.json')
    summary=read(STUDY/'summary.json')
    retr=read(R/'retrieval.lock.json')
    check(read(STUDY/'results.lock.json'),STUDY)
    check(design['source_hashes'],ROOT)
    check(retr['hashes'],R)
    require(digest(STUDY/'design.json')==summary['design_sha256']==retr['design_sha256']==read(STUDY/'design.lock.json')['design_sha256']
            and digest(STUDY/'screen.json')==design['screen_sha256'],'Precommit mismatch')
    regular,rlock,rstart=raw_by_cell('forced_test_20261214',summary,design)
    explicit,elock,estart=raw_by_cell('explicit_test_20261214',summary,design)
    require(design['frozen_utc']<retr['utc']<rstart<rlock<estart<elock<summary['scored_utc'],'Temporal order')
    cells={**regular,**explicit}
    ranks=keyed(lines(R/'rankings.jsonl'),'qid')
    sel=keyed(lines(R/'selection.jsonl'),'qid','condition')
    gold=keyed(lines(ROOT/'data/restricted/test_gold.jsonl'),'qid')
    questions=keyed(lines(ROOT/'data/restricted/test_inputs.jsonl'),'qid')
    scores=keyed(lines(STUDY/'scores.jsonl'),'qid','condition')
    coverage=keyed(lines(STUDY/'coverage.jsonl'),'qid','method')
    groups=sorted(plan['books'])
    require(set(plan['ids'])==set(ranks) and set(cells)==set(scores)=={(q,m) for q in ranks for m in 'ABCND'},'Incomplete data')
    require(len(ranks)==44 and len(groups)==8 and len(coverage)==220,'Unexpected study size')
    novels={b:{s['pid']:s['text'] for s in read(ROOT/'data/processed/books'/f'{b}.json')} for b in groups}
    table=[]
    local_index={}
    for key in sorted(ranks):
        q=questions[key]
        clues=set(gold[key]['gold_pids'])
        r,views=spans_for_question(q,novels[q['book_id']],ranks[key],sel,clues)
        r['novel']=groups.index(q['book_id'])+1
        for m,count in r['covered'].items():
            actual=coverage[key,m]
            expected=count/r['clues']
            require(close(expected,actual['full_paragraph_recall']) and
                    (count==r['clues'])==actual['all_explicit_evidence_covered'],'Independent coverage check')
        r.update({f:{} for f in ['hit','bad_quotes','citations','sufficient','input_tokens','output_tokens']})
        for m in 'ABCND':
            sent,answer,usage,uid=cells[key,m]
            require(sent=={'question':q['question'],'options':q['options'],'evidence':views[m],'item_id':uid},
                    'Gold exposure, wrong order, cutoff violation or payload drift')
            fragments=[s for block in views[m] for s in block['fragments']]
            cites=answer['citations']
            require(all(set(c)=={'pid','quote'} and c['quote'].strip() and
                        any(s['pid']==c['pid'] for s in fragments) for c in cites),'Invalid citation PID or format')
            r['bad_quotes'][m]=sum(not any(c['pid']==s['pid'] and c['quote'] in s['text'] for s in fragments) for c in cites)
            r['hit'][m]=int(answer['answer']==gold[key]['answer'])
            r['citations'][m]=len(cites)
            r['sufficient'][m]=answer['evidence_sufficient']
            r['input_tokens'][m]=usage['prompt_tokens']
            r['output_tokens'][m]=usage['completion_tokens']
            ref=scores[key,m]
            require(ref['valid'] and ref['id']==uid and ref['correct']==r['hit'][m] and ref['bad_quote']==r['bad_quotes'][m]
                    and ref['n_citations']==len(cites),'Independent answer check')
        table.append(r)
        local_index[key]=r
    random.Random(422109).shuffle(table)
    report=analyze(table)
    for pair,metric in report['paired'].items():
        orig=summary['paired'][pair]
        for k in ('mean','improved','worsened','tied'):
            require(close(metric[k],orig[k]),'Disagreement on '+pair+' '+k)
        require(close(metric['cluster_95'],orig['cluster_95_percentile']),'Bootstrap disagreement')
    for k,v in report['coverage'].items():
        require(close(v['recall'],summary['coverage'][k]['full_paragraph_recall']),'Mean recall')
    preserve(DATA,table)
    preserve(EXPECTED,report)
    preserve(STUDY/'private_diagnostic_index.json',local_index)
    preserve(PUBLIC/'independent_audit_20261214.json',{
        'design_sha256':summary['design_sha256'],'results_lock_sha256':digest(STUDY/'results.lock.json'),
        'n_raw_replies':len(cells),'n_ordinary':len(regular),'n_privileged_explicit':len(explicit),
        'coverage_cells_rebuilt':len(coverage),'n_final_selections_reconstructed':len(sel),
        'masked_table_sha256':digest(DATA),'replay_sha256':digest(EXPECTED),
        'tests':['Design, retrieval, ordinary, privileged and score locks in chronological order',
                 'Frozen file SHA-256 and request to raw answer binding',
                 'Exact pre-cutoff character partition and question + options + allowed passages only',
                 'Reconstructed top five from stored candidate scores and tie rule',
                 'Independent option, ID, finish, citation, support-flag and coverage parsing',
                 'Independently computed paired accuracy and seeded novel bootstrap'],
        'limits':'Second code path by the same AI assistant. No independent human auditor. Verifies saved inputs and responses, not provider internals, story truth, unseen pretraining or original embedding computation.'})
    return report


if __name__=='__main__':
    report=verify()
    for name in ['selection','overlap','change_vs_recall','posthoc_whole_novel_sign_flip_CA']:
        print(name, report[name])
