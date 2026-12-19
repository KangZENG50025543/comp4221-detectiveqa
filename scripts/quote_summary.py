"""Score-only, anonymous aggregate replay for the quotation re-reading experiment."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
from math import comb
import random,json
ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/quote_reading_20261219.json'

def avg(values):return round(mean(values),8)

def paired(rows,a,b,primary=False):
    if not rows:return None
    left=[r['arms'][a] for r in rows];right=[r['arms'][b] for r in rows]
    delta=[x['em']-y['em'] for x,y in zip(left,right,strict=True)]
    valid=[v for v,x,y in zip(delta,left,right,strict=True) if x['valid'] and y['valid']]
    gain=delta.count(1);loss=delta.count(-1)
    out={'n':len(rows),'first_correct':sum(v['em'] for v in left),'second_correct':sum(v['em'] for v in right),
         'gain':gain,'loss':loss,'tie':delta.count(0),'delta':avg(delta),'valid_pairs':len(valid),
         'valid_delta':avg(valid) if valid else None}
    if primary:
        groups=defaultdict(list);rng=random.Random(422120)
        for v,x in zip(rows,delta,strict=True):groups[v['hops']].append(x)
        draws=sorted(sum(sum(rng.choices(groups[k],k=len(groups[k]))) for k in sorted(groups))/len(rows) for _ in range(10000))
        def q(p):
            ix=p*(len(draws)-1);j=int(ix)
            return round(draws[j]+(ix-j)*(draws[j+1]-draws[j]),8)
        out.update(paired_95=[q(.025),q(.975)],exact_two_sided_p=min(1,2*sum(comb(gain+loss,i) for i in range(min(gain,loss)+1))/(2**(gain+loss))))
    return out

def summarize(rows):
    if Counter(row['group'] for row in rows)!=dict(musique_new=100,musique_pilot=24,detectiveqa=20,quality=12):
        raise ValueError('Incomplete or duplicated population')
    if Counter(r['hops'] for r in rows if r['group']=='musique_new')!={2:64,3:24,4:12}:
        raise ValueError('Hop strata')
    for r in rows:
        for k,v in r['arms'].items():
            if v['em'] not in (0,1) or not v['valid'] and v['em']!=0:raise ValueError('Invalid score')
            if v.get('touched') is not None and not 0<=v['touched']<=r['gold_count']:raise ValueError('Invalid support count')
        if r['historic_count']==1 and r['arms']['actual_first']!=r['arms']['actual_all']:raise ValueError('Duplicate prompt disagreement')
    result={}
    for g in ['musique_new','musique_pilot','detectiveqa','quality']:
        subset=[r for r in rows if r['group']==g]
        data={'n':len(subset),'arms':{},
              'links_minus_rank':paired(subset,'links','rank',g=='musique_new'),
              'rank_minus_one':paired(subset,'rank','one'),
              'all_minus_first':paired([r for r in subset if r['historic_count']>=2],'actual_all','actual_first')}
        for k in ('none','C','one','rank','links'):
            vals=[r['arms'][k] for r in subset]
            cell={'correct':sum(v['em'] for v in vals),'n':len(vals),'invalid':sum(not v['valid'] for v in vals)}
            tok=[v['tokens'] for v in vals if v['tokens'] is not None]
            cell['mean_prompt_tokens']=avg(tok) if tok else None
            if g.startswith('musique'):cell['mean_f1']=avg(v['f1'] for v in vals)
            if g!='quality' and k not in ('none','C'):
                cell['mean_paragraph_touch']=avg(r['arms'][k]['touched']/r['gold_count'] for r in subset)
                cell['all_touched']=sum(r['arms'][k]['touched']==r['gold_count'] for r in subset)
            data['arms'][k]=cell
        result[g]=data
    active=[v for v in rows if v['historic_count']>=2]
    if len(active)!=40:raise ValueError('Changed original multiple-citation subset')
    result['archived_multi']=paired(active,'actual_all','actual_first')
    return result

if __name__=='__main__':
    d=json.loads(REPORT.read_text(encoding='utf8'));s=summarize(d['anonymous'])
    if s!=d['summary']:raise ValueError('Results differ')
    print('Original multi vs first',s['archived_multi'])
    for g,v in s.items():
        if 'arms' in v:print(g,{k:t['correct'] for k,t in v['arms'].items()},v['links_minus_rank'])
