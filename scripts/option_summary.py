"""Package-friendly replay for fixed retrieval and counterbalanced option order."""
from collections import Counter
import json
from pathlib import Path
import random
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/options_dev_20261215.json'

def check(c):
    if not c:raise ValueError('Unexpected option study value')

def average(v):return round(mean(v),8)

def interval(rows):
    rng=random.Random(4221)
    strata=[[r['H']['hits']-r['C']['hits'] for r in rows if r['hard']==j] for j in (0,1)]
    check([len(v) for v in strata]==[49,49])
    diffs=sorted(sum(sum(rng.choices(g,k=49)) for g in strata)/392 for _ in range(10000))
    def at(p):
        pos=(len(diffs)-1)*p
        k=int(pos)
        return round(diffs[k]+(pos-k)*(diffs[k+1]-diffs[k]),8)
    return [at(.025),at(.975)]

def sample(rows):
    keys=['N','C','H']+(['U'] if 'U' in rows[0] else [])
    out={'n':len(rows),'changed_sets':sum(r['changed']>0 for r in rows),
         'mean_replacements':average(r['changed'] for r in rows),'mean_option_leaders':average(r['leaders'] for r in rows),
         'conditions':{},'comparisons':{}}
    for k in keys:
        cells=[r[k] for r in rows]
        for c in cells:
            check(0<=c['hits']<=c['valid']<=4 and c['original'] in (0,1) and 0<=c['hits']-c['original']<=3)
            check(not c['stable'] or (c['valid']==4 and c['hits'] in (0,4)))
        out['conditions'][k]={'mean_accuracy':average(c['hits']/4 for c in cells),
            'correct_presentations':sum(c['hits'] for c in cells),'original_correct':sum(c['original'] for c in cells),
            'invariant_answers':sum(c['stable'] for c in cells),'all_four_correct':sum(c['hits']==4 for c in cells),
            'invalid_outputs':sum(4-c['valid'] for c in cells),
            'average_prompt_tokens':average(c['tokens']/4 for c in cells)}
    for a,b in [('H','C'),('C','N'),('C','U'),('U','N')]:
        if b not in keys or a not in keys:continue
        deltas=[r[a]['hits']-r[b]['hits'] for r in rows]
        out['comparisons'][a+'_minus_'+b]={'mean_delta':average(x/4 for x in deltas),
              'gains':sum(v>0 for v in deltas),'losses':sum(v<0 for v in deltas),'ties':sum(v==0 for v in deltas),
              'original_gains':sum(r[a]['original']>r[b]['original'] for r in rows),
              'original_losses':sum(r[a]['original']<r[b]['original'] for r in rows)}
    if 'full' in rows[0]:
        for k in ('H','C'):
            out['conditions'][k].update(full_recall=average(r['full'][k]/r['gold_count'] for r in rows),
                  complete=sum(r['full'][k]==r['gold_count'] for r in rows))
    return out

def summarize(data):
    check(Counter(r['dataset'] for r in data)=={'quality':98,'detectiveqa':20})
    for r in data:
        check(('U' in r)==(r['dataset']=='quality') and 1<=r['leaders']<=4 and 0<=r['changed']<=4)
        if not r['changed']:check(r['C']==r['H'])
    result={}
    for name in ('quality','detectiveqa'):
        rows=[r for r in data if r['dataset']==name]
        out=sample(rows)
        if name=='quality':
            out['primary_interval']=interval(rows)
            out['by_difficulty']={str(k):sample([r for r in rows if r['hard']==k]) for k in (0,1)}
        changed=[r for r in rows if r['changed']>0]
        out['only_changed_sets']=sample(changed) if changed else None
        result[name]=out
    return result

def main():
    d=json.loads(REPORT.read_text(encoding='utf8'))
    result=summarize(d['anonymous'])
    check(result==d['summary'])
    for g,r in result.items():
        print(g,r['n'],'changed',r['changed_sets'],'original / four-order hits / stable',
              {k:(v['original_correct'],v['correct_presentations'],v['invariant_answers']) for k,v in r['conditions'].items()})
        print(r['comparisons']['H_minus_C'],r.get('primary_interval'))
    print('Option-routing and counterbalanced scores verified.')

if __name__=='__main__':main()
