"""Join reference paragraphs only after checking the locked development selections."""
from itertools import combinations
from statistics import mean
from collections import Counter
from pathlib import Path
import random
from selector_dev import ROOT,DEST,PLAN,CROSS,verify,locked_ranks,ordinary,read,rows,sha,write,ensure
from cross_dataset import coverage
from selector_summary import REPORT,METHODS,summarize

def ceiling(chunks,gold,ids):
    # A full paragraph requires every block touching it, because chunks partition
    # the source without overlap. Enumerate unions up to five, not all N choose 5.
    req=[frozenset(c['id'] for c in chunks if any(s['pid']==p for s in c['spans'])) for p in set(gold)]
    ensure(all(req),'Unsupported reference')
    choices={frozenset()}
    for s in req:
        if s<=set(ids) and len(s)<=5:
            choices|={c|s for c in choices if len(c|s)<=5}
    return len(set().union(*req)),max(sum(s<=c for s in req) for c in choices)

def generate():
    plan=verify(True)
    ranks=locked_ranks()
    # Gold data are not opened by the retrieval program.
    gold=[v for path in [ROOT/'data/restricted/dev_gold.jsonl',CROSS/'gold.jsonl',DEST/'restricted_gold.jsonl'] for v in rows(path)]
    key={x['qid']:x for x in gold}
    ensure(len(key)==len(ranks)==len(gold)==156,'Sample keys')
    prev={v['qid']:sorted(v['selected_ids']) for f in [ROOT/'runs/dev_retrieval_20261111_01/retrieval_records.jsonl',
           CROSS.parent/'retrieval/retrieval_records.jsonl'] for v in rows(f) if v['condition']=='C'}
    ensure(len(prev)==56,'Old sample sizes')
    public=[];matches=Counter()
    for v,(group,qid,_,paras,_) in zip(ranks,ordinary(),strict=True):
        ensure(v['group']==group and v['qid']==qid,'Rank alignment')
        picks=v['picks']
        ensure(set(picks)==set(METHODS),'Method drift')
        if qid in prev:matches[group]+=int(picks['C']==prev[qid])
        chunks=read(DEST/'retrieval'/v['path'])
        ids=v['ids']
        pos={b:j for j,b in enumerate(ids)}
        label=key[qid]['gold_pids']
        ensure((group=='quality')==(label is None),'Unexpected labels')
        gold=sorted(set(label)) if label else None
        need=best=pool_full=None
        if gold:
            need,best=ceiling(chunks,gold,ids)
            pool_full=coverage([chunks[j] for j in ids],gold,paras)['full_support_count']
        hops=int(qid.split(':')[1][0]) if group.startswith('musique') else None
        if group=='musique_new':ensure(hops==key[qid]['hops'],'Wrong stratum')
        out={'group':group,'hops':hops,'pool':len(ids),'available':len(chunks),'need':need,
             'gold':len(gold) if gold else None,'pool_full':pool_full,'pool_best5':best,'methods':{}}
        for method,selected in picks.items():
            ensure(selected==sorted(set(selected)) and set(selected)<=set(ids),'Invalid choice')
            blocks=[chunks[i] for i in selected]
            full=any_count=None
            if gold:
                cov=coverage(blocks,gold,paras)
                full=cov['full_support_count'];any_count=cov['any_overlap_support_count']
            cos=[v['sim'][pos[i]][pos[j]] for i,j in combinations(selected,2)]
            ensure(bool(cos),'Mean pairwise similarity needs at least two blocks')
            out['methods'][method]={'selected':len(selected),'tokens':sum(c['bge_tokens'] for c in blocks),
                  'replacements':len(set(selected)-set(picks['C'])),'similarity':round(mean(cos),8),
                  'full':full,'any':any_count}
        public.append(out)
    random.Random(422115).shuffle(public)
    doc={'protocol':sha(PLAN),'output_lock':sha(DEST/'retrieval/lock.json'),
         'source_sha256':plan['ordinary']['dataset_scout_20261013/raw/musique/musique_ans_v1.0_dev.jsonl'],
         'sampling':plan['screening'],'selection_log_counts':plan['first_reason'],'settings':plan['settings'],
         'preregistered_locally_before_scoring':plan['diagnostic'],'prior_C_exact_set_matches':dict(matches),
         'interpretation':'Development evidence retrieval only. No answer inference. Each question has equal weight within its group. The ceiling uses labels only after ranking and is not a deployable method.',
         'anonymous':public,'summary':summarize(public)}
    if REPORT.exists():ensure(read(REPORT)==doc,'Changed results')
    else:write(REPORT,doc)
    print('Scored',len(public),'Baseline set matches',dict(matches),sha(REPORT))

if __name__=='__main__':generate()
