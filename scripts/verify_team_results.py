"""Offline consistency checks for the aggregate, anonymized assisted judgments."""
from collections import Counter
from pathlib import Path
import json
import random
ROOT=Path(__file__).resolve().parents[1]

def check(ok):
    if not ok:raise ValueError('Inconsistent aggregate')

def consistency(d):
    rec=d['received'];meta=d['metadata']
    check(rec['primary']==60 and rec['extra']==12 and rec['confirmed']==72 and rec['slots_complete']==3 and rec['complete'])
    check(meta['questions']==20 and meta['distinct_books']==8 and meta['overlap']==6)
    a=d['all'];m=d['matched'];t=d['support_by_correctness']
    check(all(v['n']==60 for v in a.values()) and all(v['n']==20 for v in m.values()))
    for name,group in d['by_method'].items():
        check(group['correct']['n']+group['incorrect']['n']==20)
    check(t['correct']['n']+t['incorrect']['n']==60)
    for flag in t:
        c=Counter()
        for group in d['by_method'].values():
            row=group[flag]
            check(sum(row['ratings'].values())==row['n'])
            c.update(row['ratings'])
        check(c==t[flag]['ratings'])
    check(sum(x['ratings'].get('full',0) for x in t.values())==a['team']['full'])
    for name,row in d['change_tables'].items():
        values=a if name=='local_all' else m
        other='Pro_revision' if name=='pro_matched' else 'local'
        q=row['joint']
        check(sum(q.values())==row['n']==values['team']['n'])
        check(q['neither']+q['both_same']==row['same_vector'])
        check(q['neither']+q['second_only']==values['team']['all_same_as_initial'])
        check(q['neither']+q['first_only']==values[other]['all_same_as_initial'])
        check(all(row['same_vector']<=n<=row['n'] for n in row['field_matches'].values()))
    matrix=d['citation_local_vs_human']
    check(sum(v['n'] for v in matrix)==60)
    for k in ('human','local'):
        name='team' if k=='human' else k
        check(sum(v['n'] for v in matrix if v[k]=='full')==a[name]['full'])
    check(sum(v['n'] for v in matrix if v['human']==v['local'])==d['change_tables']['local_all']['field_matches']['citation_entailment'])
    for r in d['three_assisted_reviewers'].values():
        check(sum(r['counts'].values())==18 and r['complete_triples']==6 and r['n_unanimous']>=d['all_fields_unanimous_triples'])
    groups=d['sensitivity']['anonymous_book_counts']
    check(len(groups)==8 and sum(c['responses'] for c in groups)==60)
    check(sum(c['local_full'] for c in groups)==a['local']['full'] and sum(c['human_full'] for c in groups)==a['team']['full'])
    gap=d['sensitivity']['local_minus_team_full']
    check(abs(gap['mean']-(a['local']['full']-a['team']['full'])/60)<1e-10)

if __name__=='__main__':
    d=json.loads((ROOT/'reports/team_aggregate_20261219.json').read_text(encoding='utf8'))
    consistency(d)
    print('72 confirmations, 60 primary decisions, six triples and matched change tables reconciled.')
