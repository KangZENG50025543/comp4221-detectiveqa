"""Exploratory all-60 correction by a local model. No human data or other AI decisions are read for prompting."""
import json
import argparse
from collections import Counter
from pathlib import Path
from assisted_revision import LOCK
from assisted_allocation import BASE,FIELDS,PLAN
from build_fast_review import packet
from prepare_study_reviews import RULES,CORRECT
from import_study_reviews import CATEGORIES
from offline_probe import add_prompt,seal,run_offline,checked_outputs
from study_transport import ensure,ROOT,sha,read,write

RUN=ROOT/'runs/local_correction_20261215'
SYSTEM=RULES.split('仅输出一个 JSON 对象')[0]+'\n'+CORRECT+"""
evidence 是材料片段数组，每个片段里包含若干 pid 和 text。只输出一行 JSON 数组，使用英文双引号，按 answer_support、explanation_support、citation_entailment、possible_question_issue、consistency 的顺序给出五个英文标签。严格使用上面的取值，不要解释，不要输出额外内容。"""

def prepare():
    ensure(not RUN.exists(),'Existing run')
    page,links,d=packet()
    records=[]
    for k,link in sorted(links.items()):
        c=page['cards'][k]
        data={x:c[x] for x in ('question','options','evidence','response')}
        data['initial_review']=c['draft']
        msg=json.dumps(data,ensure_ascii=False,separators=(',',':'))
        ensure('<|' not in msg and '|>' not in msg,'Unexpected control marker')
        text='<|im_start|>system\n'+SYSTEM+'<|im_end|>\n<|im_start|>user\n'+msg+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        records.append({'alias':link['source'],'prompt':add_prompt(RUN,text)})
    ensure(len(records)==len({r['alias'] for r in records})==60,'Population')
    design={'stage':'Exploratory full AI correction added after the 20-pair Pro results and before new human data.',
            'information':'All and only the same five initial labels, note, check and visible materials as the human page. No initial PID list. Model returns a vector only.',
            'human_batch':page['batch'],'score':'Compare to each of 60 primary owner judgments, no pooling of shared checks. Descriptive joint and per-field change rates. Strict output validity. Compare Pro revision in its 20 preselected cases separately. No arm is ground truth.'}
    seal(RUN,design,records,[PLAN,LOCK,Path(__file__),ROOT/'scripts/build_fast_review.py',
              ROOT/'scripts/prepare_study_reviews.py',ROOT/'scripts/import_study_reviews.py'])

def parse(rec,card):
    if rec['stop']!='end' or rec['utf8_error']:return None,'incomplete'
    try:v=json.loads(rec['answer'])
    except (TypeError,ValueError):return None,'json'
    if type(v)!=list or len(v)!=len(FIELDS):return None,'shape'
    out=dict(zip(FIELDS,v,strict=True))
    if any(type(x)!=str or x not in CATEGORIES[f] for f,x in out.items()):return None,'label'
    if (out['answer_support']=='not_applicable')!=card['response']['abstain']:return None,'abstention'
    if (out['citation_entailment']=='no_citations')!=(not card['response']['citations']):return None,'citation'
    return out,None

def local_assessments(payload,links):
    p,records,replies=checked_outputs(RUN)
    ensure(p['design']['human_batch']==payload['batch'],'Human page differs')
    alias={v['source']:k for k,v in links.items()}
    ensure(len(records)==60 and set(alias)=={v['alias'] for v in records},'Missing assessment')
    valid={};invalid=Counter()
    for row in records:
        r=row['alias']
        result,error=parse(replies[row['prompt']],payload['cards'][alias[r]])
        if error:invalid[error]+=1
        else:valid[r]=result
    return valid,dict(invalid)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('prepare','run','verify'))
    action=a.parse_args().action
    if action=='prepare':prepare()
    if action=='run':run_offline(RUN)
    if action=='verify':
        p,links,_=packet()
        v,bad=local_assessments(p,links)
        print('Valid local assessments',len(v),'errors',bad)
