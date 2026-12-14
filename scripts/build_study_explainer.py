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
    text=json.dumps(export,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    page=Path(__file__).with_name('study_explainer.html').read_text(encoding='utf8')
    require(page.count('@@ANON@@')==1,'Missing data location')
    out=ROOT/'output'/'ProjectExplained_CN.html'
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(page.replace('@@ANON@@',text),encoding='utf8',newline='\n')
    return out

if __name__=='__main__':print(build())
