"""Post-hoc decomposition of fixed selections. Does not rerank or send new prompts."""
from pathlib import Path
from collections import Counter
import sys
import statistics

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_design import SITE, check_design
from study_transport import read,rows,ensure
from study_retrieve import load_records, DEST
from review_outcomes import unchanged_or_new
from replay_study import bottleneck

def run():
    _,g=check_design()
    records=load_records(g)
    data=read(SITE/'private_diagnostic_index.json')
    clues={q['qid']:set(q['gold_pids']) for q in rows(ROOT/'data/restricted/test_gold.jsonl')}
    ranked={r['qid']:r for r in rows(DEST/'rankings.jsonl')}
    extra=[]
    max_delta=0.
    changed=rank_shift=top5_shift=0
    for qid in g['ids']:
        r=ranked[qid]
        pool=r['dense_top50']
        b=r['B_scores'];c=r['C_scores']
        d=pool[:10]
        gaps=[abs(x-y) for x,y in zip(b,c)]
        changed+=int(any(gaps))
        max_delta=max(max_delta,max(gaps))
        def order(p,v):
            return [x for _,x in sorted(zip([-s for s in v],p,strict=True))]
        before=order(d,b)
        prefix=order(d,c[:len(d)])
        rank_shift+=int(before!=prefix)
        top5_shift+=int(set(before[:5])!=set(prefix[:5]))
        after=order(pool,c)
        ensure(set(before[:5])==set(records[qid,'B']['ids']) and
               set(after[:5])==set(records[qid,'C']['ids']),'Ranking disagreement')
        if bottleneck(data[qid],'C')!='selection_miss_within_five':
            continue
        source=read(DEST/(qid+'.json'))
        need={block['id'] for block in source if any(s['pid'] in clues[qid] for s in block['spans'])}
        ranks=sorted(after.index(x)+1 for x in need)
        ensure(need<=set(pool) and len(need)<=5 and ranks[-1]>5,'Incorrect feasible subset')
        extra.append({'qid':qid,'required':len(need),'last_required':ranks[-1],
                      'all_ranks':ranks,'missing_blocks':sum(n>5 for n in ranks),
                      'C_correct':data[qid]['hit']['C']})
    ensure(extra,'No feasible misses')
    last=sorted(x['last_required'] for x in extra)
    report={'n':len(data),'C_feasible_missed':len(extra),
            'C_missing_blocks_histogram':dict(sorted(Counter(str(i['missing_blocks']) for i in extra).items())),
            'C_last_required_positions':last,
            'C_last_required_median':statistics.median(last),
            'C_feasible_missed_correct':sum(x['C_correct'] for x in extra),
            'shared_BC_candidates':{'n_any_raw_score_difference':changed,'max_absolute_difference':max_delta,
                'different_order_within_shared':rank_shift,'different_top_five_within_shared':top5_shift},
            'meaning':'Post-hoc rank locations of the last required block among feasible C misses. Does not test a new cutoff. B and C independently scored the shared prefix.'}
    unchanged_or_new(ROOT/'reports/rank_diagnostic_20261214.json',report)
    unchanged_or_new(SITE/'rank_diagnostic_private.json',extra)
    return report


if __name__=='__main__':print(run())
