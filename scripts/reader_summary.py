"""Recompute local-reader comparisons from score-only, anonymous per-item cells."""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/reader_dev_20261215.json'
ORDINARY=('C','none','diverse','near','bridge')
PAIRS=(('C','none'),('diverse','C'),('near','C'),('bridge','C'),
       ('restore','sham'),('restore','C'),('sham','C'),('support_only','C'),('support_only','restore'))

def valid(condition):
    if not condition:raise ValueError('Inconsistent anonymous data')

def avg(x):return round(mean(x),8)

def sign_test(win,loss):
    n=win+loss
    return min(1,2*sum(math.comb(n,x) for x in range(min(win,loss)+1))/(2**n))

def interval(arr):
    k=len(arr)
    rng=random.Random(4221)
    values=sorted(sum(rng.choices(arr,k=k))/k for _ in range(10000))
    def q(p):
        z=p*(len(values)-1)
        a=int(z)
        return round(values[a]+(z-a)*(values[a+1]-values[a]),8)
    return [q(.025),q(.975)]

def describe(cells):
    v={'n':len(cells),'correct':sum(c['em'] for c in cells),'em':avg(c['em'] for c in cells),
       'format_fail':sum(not c['valid'] for c in cells),'prompt_tokens':avg(c['prompt_tokens'] for c in cells)}
    if cells[0]['f1'] is not None:v['f1']=avg(c['f1'] for c in cells)
    return v

def contrast(rows,first,second,primary=False):
    pairs=[(r['arms'][first],r['arms'][second]) for r in rows if first in r['arms'] and second in r['arms']]
    if not pairs:return None
    deltas=[a['em']-b['em'] for a,b in pairs]
    v={'n':len(pairs),'first_correct':sum(a['em'] for a,b in pairs),'second_correct':sum(b['em'] for a,b in pairs),
       'both_correct':sum(a['em'] and b['em'] for a,b in pairs),'gain':deltas.count(1),'loss':deltas.count(-1),
       'both_wrong':sum(int(not a['em'] and not b['em']) for a,b in pairs),'em_delta':avg(deltas),
       'mean_absolute_prompt_token_gap':avg(abs(a['prompt_tokens']-b['prompt_tokens']) for a,b in pairs),
       'distinct_prompts':sum(a['variant']!=b['variant'] for a,b in pairs)}
    if pairs[0][0]['f1'] is not None:v['f1_delta']=avg(a['f1']-b['f1'] for a,b in pairs)
    if primary:
        v['exact_two_sided_p']=round(sign_test(v['gain'],v['loss']),10)
        v['paired_bootstrap_95']=interval(deltas)
    return v

def summarize(records):
    groups=defaultdict(list)
    for row in records:
        g=row['group'];s=row['status'];arms=row['arms']
        extra={'paired':{'restore','sham','support_only'},'already_complete':{'support_only'},
               'no_length_control':{'support_only'},'needs_more_than_five':set(),'no_support_labels':set()}[s]
        valid(set(arms)==set(ORDINARY)|extra and (s=='no_support_labels')==(g=='quality'))
        variants={}
        for k,c in arms.items():
            valid(c['em'] in (0,1) and type(c['valid']) is bool and c['prompt_tokens']>0 and (c['valid'] or c['em']==0))
            valid(c['f1'] is None if not g.startswith('musique') else 0<=c['f1']<=1)
            valid(variants.setdefault(c['variant'],c)==c)
        groups[g].append(row)
    valid({g:len(v) for g,v in groups.items()}=={'musique_new':100,'musique_pilot':24,'quality':12,'detectiveqa':20})
    valid(Counter(r['status'] for r in groups['musique_new'])==Counter(paired=42,already_complete=58))
    out={}
    for g,rows in sorted(groups.items()):
        arms=defaultdict(list)
        strata=defaultdict(list)
        for r in rows:
            strata[r['status']].append(r)
            for k,c in r['arms'].items():arms[k].append(c)
        comparisons={}
        for a,b in PAIRS:
            v=contrast(rows,a,b,g=='musique_new' and (a,b)==('restore','sham'))
            if v:comparisons[a+'_minus_'+b]=v
        by_status={}
        for s,items in sorted(strata.items()):
            by_status[s]={k:describe([v['arms'][k] for v in items]) for k in items[0]['arms']}
        out[g]={'n':len(rows),'arms':{k:describe(cells) for k,cells in sorted(arms.items())},
                'by_status':by_status,'paired':comparisons}
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('json',nargs='?',type=Path,default=REPORT)
    data=json.loads(p.parse_args().json.read_text(encoding='utf8'))
    summary=summarize(data['anonymous'])
    valid(summary==data['summary'])
    for g,d in summary.items():
        print(g,{k:(v['correct'],v['n']) for k,v in d['arms'].items()})
        if 'restore_minus_sham' in d['paired']:print('restore - sham',d['paired']['restore_minus_sham'])
    print('Replayed item counts, comparisons, primary bootstrap and exact sign test.')

if __name__=='__main__':main()
