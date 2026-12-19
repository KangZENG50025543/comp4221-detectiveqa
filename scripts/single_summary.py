"""Replay post-hoc single-quotation sensitivity from anonymous correctness indicators."""
from pathlib import Path
import json
from collections import Counter
from statistics import mean
REPORT=Path(__file__).resolve().parents[1]/'reports/quote_singletons_20261219.json'

def stats(group):
    def any_hit(v):return any(x['hit'] for x in v['single'])
    def first(v):return v['single'][v['top']]['hit']
    def combined(v):return v['all']['hit']
    def rev(v):return v['reverse']['hit']
    return {'n':len(group),'first':sum(first(x) for x in group),'all':sum(combined(x) for x in group),
            'any_single':sum(any_hit(x) for x in group),
            'expected_uniform_one':round(mean(mean(t['hit'] for t in x['single']) for x in group),8),
            'first_missed_other_single_available':sum(not first(x) and combined(x) and any_hit(x) for x in group),
            'only_combined':sum(combined(x) and not any_hit(x) for x in group),
            'only_combined_both_orders':sum(combined(x) and rev(x) and not any_hit(x) for x in group),
            'some_single_but_combined_wrong':sum(any_hit(x) and not combined(x) for x in group),
            'reverse_correct':sum(rev(x) for x in group),'order_correctness_flips':sum(combined(x)!=rev(x) for x in group),
            'invalid_cells':sum(not z['valid'] for v in group for z in v['single']+[v['all'],v['reverse']])}

def summarize(rows):
    result={}
    for r in rows:
        if not 0<=r['top']<len(r['single']) or not 2<=len(r['single'])<=4:raise ValueError('Bad index')
        for x in r['single']+[r['all'],r['reverse']]:
            if x['hit'] not in (0,1) or (x['hit'] and not x['valid']):raise ValueError('Bad outcome')
    if Counter(r['selection'] for r in rows)!=dict(archived=40,ranked=155):raise ValueError('Missing group')
    for family in ('archived','ranked'):
        sub=[r for r in rows if r['selection']==family]
        result[family]={g:stats([x for x in sub if x['group']==g]) for g in sorted({x['group'] for x in sub})}
        if family=='archived':result[family]['combined']=stats(sub)
    return result

if __name__=='__main__':
    obj=json.loads(REPORT.read_text(encoding='utf8'))
    d=summarize(obj['anonymous'])
    if d!=obj['summary']:raise ValueError('Mismatch')
    print('New inferences',obj['new_calls'])
    print('Original citations',d['archived']['combined'])
    print('MuSiQue 100 ranked',d['ranked']['musique_new'])
