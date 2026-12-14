"""Standard-library replay of anonymous numeric rows. No model, source texts or labels required."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
import argparse
import json
import math
import random

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/selector_dev_20261215.json'
METHODS=('C','diverse','near','bridge')

def check(flag):
    if not flag:raise ValueError('Invalid or inconsistent numeric record')

def percentile(values,fraction):
    p=fraction*(len(values)-1)
    a=int(p);f=p-a
    return values[a]*(1-f)+values[min(a+1,len(values)-1)]*f

def bootstrap(grouped):
    rng=random.Random(4221)
    groups=[grouped[k] for k in sorted(grouped)]
    n=sum(map(len,groups))
    draws=sorted(sum(sum(rng.choices(g,k=len(g))) for g in groups)/n for _ in range(10000))
    return [round(percentile(draws,p),8) for p in (.025,.975)]

def m(items):return round(mean(items),8)

def validate(v):
    check(set(v['methods'])==set(METHODS) and v['pool']==min(50,v['available']) and v['available']>0)
    is_quality=v['group']=='quality'
    check((v['gold'] is None)==is_quality)
    if not is_quality:
        check(0<=v['pool_best5']<=v['pool_full']<=v['gold'] and v['gold']>0)
        check(0<v['need']<=v['available'])
        check((v['pool_best5']==v['gold'])==(v['need']<=5 and v['pool_full']==v['gold']))
    for key,x in v['methods'].items():
        check(x['selected']==min(5,v['pool']) and x['tokens']>0)
        check(0<=x['replacements']<=x['selected'] and -1.00001<=x['similarity']<=1.00001)
        check(x['replacements']==0 if key=='C' else True)
        if is_quality:
            check(x['full'] is None and x['any'] is None)
        else:
            check(0<=x['full']<=x['any']<=v['gold'] and x['full']<=v['pool_best5'])
            if x['replacements']==0:check(x['full']==v['methods']['C']['full'])

def stats(rows,ci=False):
    labelled=rows[0]['group']!='quality'
    result={'n':len(rows),'pool_mean':m(x['pool'] for x in rows),
            'all_blocks_in_pool':sum(x['pool']==x['available'] for x in rows),'methods':{}}
    if labelled:
        result.update(pool_recall=m(x['pool_full']/x['gold'] for x in rows),
                      best_possible_at_five_in_pool=m(x['pool_best5']/x['gold'] for x in rows),
                      all_gold_within_pool=sum(x['pool_full']==x['gold'] for x in rows),
                      all_fit_in_five=sum(x['need']<=5 for x in rows),
                      all_fit_in_five_from_pool=sum(x['pool_best5']==x['gold'] for x in rows))
    for key in METHODS:
        entries=[x['methods'][key] for x in rows]
        a={'mean_selected':m(x['selected'] for x in entries),'mean_tokens':m(x['tokens'] for x in entries),
           'changed_sets':sum(x['replacements']>0 for x in entries),
           'replaced_blocks':sum(x['replacements'] for x in entries),
           'mean_cosine':m(x['similarity'] for x in entries)}
        if labelled:
            delta=[(x['methods'][key]['full']-x['methods']['C']['full'])/x['gold'] for x in rows]
            a.update(recall=m(x['methods'][key]['full']/x['gold'] for x in rows),
                     any_recall=m(x['methods'][key]['any']/x['gold'] for x in rows),
                     complete=sum(x['methods'][key]['full']==x['gold'] for x in rows),
                     net_vs_C=m(delta),gain=sum(d>0 for d in delta),tie=sum(d==0 for d in delta),loss=sum(d<0 for d in delta),
                     lost_complete=sum(x['methods']['C']['full']==x['gold']>x['methods'][key]['full'] for x in rows),
                     added_complete=sum(x['methods'][key]['full']==x['gold']>x['methods']['C']['full'] for x in rows))
            if ci and key!='C':
                strata=defaultdict(list)
                for row,d in zip(rows,delta,strict=True):strata[row['hops']].append(d)
                a['paired_bootstrap_95']=bootstrap(strata)
        result['methods'][key]=a
    return result

def summarize(rows):
    groups=defaultdict(list)
    for x in rows:
        validate(x)
        groups[x['group']].append(x)
    check({g:len(v) for g,v in groups.items()}=={'musique_new':100,'musique_pilot':24,'detectiveqa':20,'quality':12})
    check(Counter(x['hops'] for x in groups['musique_new'])==Counter({2:64,3:24,4:12}))
    out={}
    for g,items in sorted(groups.items()):
        out[g]=stats(items,g=='musique_new')
        if g.startswith('musique'):
            out[g]['by_hops']={str(h):stats([x for x in items if x['hops']==h]) for h in (2,3,4)}
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('file',nargs='?',type=Path,default=REPORT)
    obj=json.loads(parser.parse_args().file.read_text(encoding='utf8'))
    result=summarize(obj['anonymous'])
    check(result==obj['summary'])
    for group,g in result.items():
        print(group,g['n'],'pool',g.get('pool_recall'),'best',g.get('best_possible_at_five_in_pool'))
        for k,x in g['methods'].items():
            print(' ',k,'recall',x.get('recall'),'complete',x.get('complete'),'changed',x['changed_sets'],
                  'gain/tie/loss',x.get('gain'),x.get('tie'),x.get('loss'),'CI',x.get('paired_bootstrap_95'))
    print('Recomputed all counts, means and predeclared intervals.')

if __name__=='__main__':main()
