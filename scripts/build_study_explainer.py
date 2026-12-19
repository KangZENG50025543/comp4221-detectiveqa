"""Render a team explainer using the masked replay only. No requests or private form content."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay_study import analyze,DATA,EXPECTED,ROOT,close,require

def build():
    rows=json.loads(DATA.read_text(encoding='utf8'))
    stats=analyze(rows)
    require(close(stats,json.loads(EXPECTED.read_text(encoding='utf8'))),'Inconsistent outcome table')
    require(stats['n']==44 and stats['hit']['A']['correct']==29 and stats['hit']['C']['correct']==34
            and stats['selection']['C']['selection_miss_within_five']=={'n':15,'correct':12},'Revisit text before reusing')
    export={'rows':[{k:r[k] for k in ('novel','hit','clues','required_blocks','covered')} for r in rows],
            'intervals':{k:s['cluster_95'] for k,s in stats['paired'].items()}}
    def report(name):
        return json.loads((ROOT/'reports'/name).read_text(encoding='utf8'))
    trials=report('reader_dev_20261215.json')['summary']
    selectors=report('selector_dev_20261215.json')['summary']['musique_new']['methods']
    alternatives=report('options_dev_20261215.json')['summary']
    auto=report('assisted_ai_20261215.json')['analysis']
    keys=['C','diverse','near','bridge']
    require([selectors[k]['complete'] for k in keys]==[58,55,57,58],'Revisit selection table')
    require([trials['musique_new']['arms'][k]['correct'] for k in keys]==[37,35,36,35],'Revisit local answers')
    require([auto[k]['all_agree'] for k in ['initial_vs_local_revision','initial_vs_AI_revision',
                'local_revision_vs_Pro_revision','same_items_initial_vs_independent']]==[21,17,9,9],'Revisit assisted counts')
    export['interventions']={}
    for g in ('musique_new','musique_pilot','detectiveqa'):
        cases=trials[g]['paired']
        t=cases['restore_minus_sham']
        export['interventions'][g]=dict(n=t['n'],baseline=cases['restore_minus_C']['second_correct'],
             restored=t['first_correct'],sham=t['second_correct'],gain=t['gain'],loss=t['loss'],neither=t['both_wrong'])
    mc=trials['musique_new']
    require(mc['paired']['restore_minus_sham']['paired_bootstrap_95']==[.0952381,.33333333] and
        mc['paired']['restore_minus_sham']['both_wrong']==28 and mc['by_status']['paired']['support_only']['correct']==20,
        'Revisit matched diagnostic')
    export['routes']={k:{a:v for a,v in d.items() if a in ('n','conditions','comparisons','changed_sets','primary_interval')}
                      for k,d in alternatives.items()}
    current=report('team_aggregate_20261219.json')
    q=report('quote_reading_20261219.json')
    s=report('quote_singletons_20261219.json')
    x=report('citation_scope_20261219.json')
    require(current['received']['complete'] and current['support_by_correctness']['correct']['ratings']==
            {'full':15,'partial':22,'none':5} and current['all']['local']['full']==52,'Review snapshot changed')
    require([current['matched'][k]['full'] for k in ('team','Pro_revision','local')]==[8,7,17] and
            current['all_fields_unanimous_triples']==4,'Check reviewer analysis')
    require(q['summary']['musique_new']['links_minus_rank']['paired_95']==[-.03,.05] and
            s['summary']['archived']['combined']['first_missed_other_single_available']==8,'Check quotation probe')
    require(x['summary']['combined']['background']['first_full']==39 and
            x['summary']['combined']['background']['second_full']==35,'Check background analysis')
    export['team']=current['support_by_correctness']
    export['singleCases']=s['summary']['archived']
    text=json.dumps(export,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    page=Path(__file__).with_name('study_explainer.html').read_text(encoding='utf8')
    require(page.count('@@ANON@@')==1,'Missing data location')
    out=ROOT/'output'/'ProjectExplained_CN.html'
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(page.replace('@@ANON@@',text),encoding='utf8',newline='\n')
    return out

if __name__=='__main__':print(build())
