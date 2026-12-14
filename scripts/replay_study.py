"""Offline reproduction from masked outcomes. Python 3.10+, standard library only."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean
import argparse
import json
import math
import random

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'reports'/'masked_study_20261214.json'
EXPECTED=ROOT/'reports'/'study_replay_20261214.json'
METHODS=('pool10','pool50','A','B','C')
PAIRS=('CA','CB','BA','AN','DC')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def ratio(a,b):
    return a/b if b else None


def quantile(sorted_values, fraction):
    loc=(len(sorted_values)-1)*fraction
    low=math.floor(loc)
    return sorted_values[low]+(sorted_values[math.ceil(loc)]-sorted_values[low])*(loc-low)


def paired(rows,fn,draws=10000,seed=4221):
    # Keep the two outcomes together throughout resampling.
    groups=defaultdict(list)
    for row in rows:
        groups[row['novel']].append(fn(row))
    sizes=[len(groups[k]) for k in sorted(groups)]
    sums=[math.fsum(groups[k]) for k in sorted(groups)]
    ds=[d for vs in groups.values() for d in vs]
    result={'n':len(rows),'novels':len(groups),'mean':fmean(ds),
            'improved':sum(x>0 for x in ds),'tied':sum(x==0 for x in ds),'worsened':sum(x<0 for x in ds),
            'equal_novel':fmean(map(lambda x: x[0]/x[1],zip(sums,sizes))),
            'omit_one':None,'cluster_95':None}
    if len(groups)>1:
        result['omit_one']=[(math.fsum(sums)-s)/(len(rows)-n) for s,n in zip(sums,sizes)]
        rng=random.Random(seed)
        boot=[]
        for _ in range(draws):
            indices=[int(rng.random()*len(sizes)) for _ in sizes]
            boot.append(math.fsum(sums[j] for j in indices)/sum(sizes[j] for j in indices))
        boot.sort()
        result['cluster_95']=[quantile(boot,p) for p in (.025,.975)]
    return result


def sign_sensitivity(rows, a='C', b='A'):
    # Post-hoc, not the primary interval. Under a paired exchangeability null,
    # flip the two methods jointly within each work and enumerate every assignment.
    by=Counter()
    for row in rows:
        by[row['novel']]+=row['hit'][a]-row['hit'][b]
    ds=[d for d in by.values() if d]
    require(len(ds)<=18,'Use a sampler for more than 18 informative works')
    n=sum(abs(sum(d*s for d,s in zip(ds,signs)))>=abs(sum(ds))
          for signs in product([-1,1],repeat=len(ds)))
    return {'nonzero_works':len(ds),'assignments':2**len(ds),'as_extreme':n,'two_sided':n/(2**len(ds))}


def bottleneck(r,method):
    """Classify in a fixed order. 'outside' can also be over budget."""
    pool='pool50' if method=='C' else 'pool10'
    if r['covered'][method]==r['clues']:
        return 'complete'
    if r['covered'][pool]<r['clues']:
        return 'outside_pool'
    if r['required_blocks']>5:
        return 'over_five_within_pool'
    return 'selection_miss_within_five'


def movement(x):
    return 'more' if x>0 else ('less' if x<0 else 'same')


def validate(rows):
    require(rows and isinstance(rows,list),'Expected a table of outcomes')
    for r in rows:
        require(set(r)=={'novel','hit','clues','covered','required_blocks','overlap_BC','chunks',
                         'bad_quotes','citations','sufficient','input_tokens','output_tokens'},'Unexpected fields')
        for field in ('hit','bad_quotes','citations','sufficient','input_tokens','output_tokens'):
            require(set(r[field])==set('ABCND'),'Unpaired condition')
        require(all(type(x) is int and x in (0,1) for x in r['hit'].values()),'Bad hit')
        require(all(x in ('yes','no','unclear') for x in r['sufficient'].values()),'Bad flag')
        require(type(r['novel']) is int and r['novel']>0,'Bad group')
        require(set(r['covered'])==set(METHODS),'Missing coverage')
        g=r['clues']
        require(type(g) is int and g>0 and 0<r['required_blocks']<=r['chunks'] and r['chunks']>=5,'Bad count')
        require(type(r['overlap_BC']) is int and 0<=r['overlap_BC']<=5,'Bad overlap')
        c=r['covered']
        require(all(type(x) is int and 0<=x<=g for x in c.values()) and
                max(c['A'],c['B'])<=c['pool10']<=c['pool50'] and c['C']<=c['pool50'],'Impossible recall')
        require(all(c[m]<g for m in 'ABC') or r['required_blocks']<=5,'Impossible capacity')
        for m in 'ABCND':
            require(all(type(r[f][m]) is int and r[f][m]>=0 for f in ['input_tokens','output_tokens','citations','bad_quotes'])
                    and r['citations'][m]>=r['bad_quotes'][m],'Bad count')
    return rows


def analyze(rows):
    validate(rows)
    n=len(rows)
    sets=sorted({r['novel'] for r in rows})
    hit=lambda r,c:r['hit'][c]
    rec=lambda r,c:r['covered'][c]/r['clues']
    result={'n':n,'novels':len(sets),'hit':{},'coverage':{},'paired':{},'recall_differences':{},
            'all_covered_differences':{},'selection':{},'by_novel':{},'change_vs_recall':{},'overlap':{}}
    for k in sets:
        group=[r for r in rows if r['novel']==k]
        result['by_novel'][str(k)]={'n':len(group),**{c:sum(hit(r,c) for r in group) for c in 'ABCND'}}
    for c in 'ABCND':
        yes=[r for r in rows if r['sufficient'][c]=='yes']
        result['hit'][c]={'correct':sum(hit(r,c) for r in rows),'accuracy':fmean(hit(r,c) for r in rows),
                          'declared_sufficient':len(yes),'sufficient_but_wrong':sum(not hit(r,c) for r in yes),
                          **{x:sum(r[x][c] for r in rows) for x in ['bad_quotes','citations','input_tokens','output_tokens']}}
    for c in METHODS:
        full=[r for r in rows if rec(r,c)==1]
        result['coverage'][c]={'recall':fmean(rec(r,c) for r in rows),'complete':len(full),
                               'none':sum(rec(r,c)==0 for r in rows)}
        if c in 'ABC':
            result['coverage'][c].update(correct_complete=sum(hit(r,c) for r in full),
                                        correct_incomplete=sum(hit(r,c) for r in rows if rec(r,c)<1),
                                        correct_none=sum(hit(r,c) for r in rows if rec(r,c)==0))
    for a,b in PAIRS:
        pair=a+'-'+b
        result['paired'][pair]=paired(rows,lambda r:hit(r,a)-hit(r,b))
        if a in 'ABC' and b in 'ABC':
            parts={}
            for sign,word in [(1,'gain'),(-1,'loss'),(0,'tie')]:
                sample=[r for r in rows if hit(r,a)-hit(r,b)==sign]
                parts[word]={'n':len(sample),'N_correct':sum(hit(r,'N') for r in sample),
                             'recall':dict(sorted(Counter(movement(rec(r,a)-rec(r,b)) for r in sample).items())),
                             'no_recall_gain_and_N_correct':sum(rec(r,a)<=rec(r,b) and hit(r,'N') for r in sample)}
            result['change_vs_recall'][pair]=parts
    for a,b in [('C','A'),('C','B'),('B','A'),('pool50','pool10')]:
        result['recall_differences'][a+'-'+b]=paired(rows,lambda r:rec(r,a)-rec(r,b))
        result['all_covered_differences'][a+'-'+b]=paired(rows,lambda r:int(rec(r,a)==1)-int(rec(r,b)==1))
    for m in 'BC':
        keyed=defaultdict(list)
        for r in rows:
            keyed[bottleneck(r,m)].append(r)
        result['selection'][m]={k:{'n':len(rs),'correct':sum(hit(r,m) for r in rs)} for k,rs in sorted(keyed.items())}
    result['overlap']={'same_BC':sum(r['overlap_BC']==5 for r in rows),
                       'same_BC_changed_score':sum(r['overlap_BC']==5 and hit(r,'B')!=hit(r,'C') for r in rows),
                       'shared_blocks_mean':fmean(r['overlap_BC'] for r in rows),
                       'short_of_50':sum(r['chunks']<50 for r in rows),'short_of_10':sum(r['chunks']<10 for r in rows),
                       'total_over_five':sum(r['required_blocks']>5 for r in rows)}
    result['posthoc_whole_novel_sign_flip_CA']=sign_sensitivity(rows)
    return result


def close(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and set(a)==set(b) and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return isinstance(b,(float,int)) and math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12)
    return a==b


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='Print all statistics')
    args=parser.parse_args()
    rows=json.loads(DATA.read_text(encoding='utf8'))
    out=analyze(rows)
    require(close(out,json.loads(EXPECTED.read_text(encoding='utf8'))),'Published and computed results differ')
    if args.full:
        print(json.dumps(out,indent=2))
    print('Verified %s paired questions across %s novels.'%(out['n'],out['novels']))
    for name,stat in out['hit'].items():
        print(f"{name}  {stat['correct']}/{out['n']}  {100*stat['accuracy']:.2f}%")
    for k in ['C-A','C-B']:
        stat=out['paired'][k]
        low,high=stat['cluster_95']
        print(f"{k}  {100*stat['mean']:+.2f} pp  95% work bootstrap [{100*low:+.2f}, {100*high:+.2f}]")
    print('All published replay statistics agree.')


if __name__=='__main__':
    main()
