"""Replay the citation background ablation without a model or private data."""
import json
from pathlib import Path
from collections import Counter,defaultdict
from math import comb
import random

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/citation_scope_20261219.json'
COMPS={'background':('original_visible','original_quotes'),
       'control_background':('control_visible','control_quotes'),
       'original_vs_control_quoted':('original_quotes','control_quotes'),
       'original_vs_control_visible':('original_visible','control_visible'),
       'multi_vs_first_quoted':('original_quotes','first_quotes'),
       'multi_vs_first_visible':('original_visible','first_visible')}

def interval(groups):
    rng=random.Random(422119)
    strata=[groups[k] for k in sorted(groups)]
    n=sum(map(len,strata))
    sims=sorted(sum(sum(rng.choices(g,k=len(g))) for g in strata)/n for _ in range(10000))
    def point(p):
        x=(len(sims)-1)*p;i=int(x)
        return round(sims[i]+(x-i)*(sims[i+1]-sims[i]),8)
    return [point(.025),point(.975)]

def compare(group,key,primary=False):
    a,b=COMPS[key]
    items=[x for x in group if not key.startswith('multi_') or x['n_cites']>1]
    pairs=[(x['dataset'],x['labels'][a],x['labels'][b]) for x in items if x['labels'].get(a) and x['labels'].get(b)]
    n=len(pairs)
    if n==0:return {'eligible':len(items),'paired':0}
    first=sum(u=='full' for _,u,v in pairs)
    second=sum(v=='full' for _,u,v in pairs)
    g=sum(u=='full' and v!='full' for _,u,v in pairs)
    l=sum(u!='full' and v=='full' for _,u,v in pairs)
    both=first-g
    result={'eligible':len(items),'paired':n,'first_full':first,'second_full':second,'first_only':g,'second_only':l,
            'both_full':both,'neither_full':n-g-l-both,'full_rate_difference':round((g-l)/n,8),
            'same_label':sum(u==v for _,u,v in pairs)}
    if primary:
        by=defaultdict(list)
        for ds,u,v in pairs:by[ds].append(int(u=='full')-int(v=='full'))
        result['paired_95']=interval(by)
        result['exact_two_sided_p']=min(1,2*sum(comb(g+l,i) for i in range(min(g,l)+1))/(2**(g+l)))
    return result

def summarize(data):
    if Counter(v['dataset'] for v in data)!=dict(detectiveqa=18,musique=16,quality=10):raise ValueError('Unexpected sample')
    for item in data:
        if not all(y in (None,'full','partial','none','unclear') for y in item['labels'].values()):raise ValueError('Bad score')
        if item['n_cites']==1:
            if any(item['labels']['first_'+k]!=item['labels']['original_'+k] for k in ['visible','quotes']):raise ValueError('Single citation mismatch')
    return {g:{k:compare([z for z in data if g=='combined' or g==z['dataset']],k,g=='combined' and k=='background')
            for k in COMPS} for g in ('combined','detectiveqa','musique','quality')}

if __name__=='__main__':
    rep=json.loads(REPORT.read_text(encoding='utf8'))
    computed=summarize(rep['anonymous'])
    if computed!=rep['summary']:raise ValueError('Summary changed')
    print(computed['combined']['background'])
    for key,ds in computed.items():
        print(key,{k:(v['first_full'],v['second_full'],v['paired']) for k,v in ds.items() if v['paired']})
