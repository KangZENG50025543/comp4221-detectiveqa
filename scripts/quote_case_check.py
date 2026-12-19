"""Post-hoc diagnostic of the single combination-only hit in archived development quotes."""
from pathlib import Path
from itertools import permutations
from collections import Counter
import json,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from quote_singletons import DIR,READER,SELECT
from offline_probe import add_prompt,seal,run_offline,checked_outputs
from citation_scope_dev import eligible_items
from prepare_local_reader import prompt
from study_transport import ensure,ROOT,rows,sha,read
from run_local_reader import locked_answers,SITE
from review_outcomes import unchanged_or_new

CASE=ROOT/'runs/archived_quote_case_20261219'
ID='zh-human-27-1'
def main():
    _,_,one=checked_outputs(DIR)
    _,_,prev=checked_outputs(READER)
    _,jobs,_=checked_outputs(SELECT)
    prior=locked_answers()
    prev={**one,**prev,**prior}
    job=next(v for v in jobs if v['qid']==ID)
    cjob=next(v for v in rows(SITE/'arms.jsonl') if v['qid']==ID)
    item=next(v for t,v,a,e in eligible_items() if not e and t['qid']==ID)
    quotes=job['archived']
    ensure(len(quotes)==3 and job['group']=='detectiveqa','Unexpected case')
    source={f['pid']:f['text'] for b in item['evidence'] for f in b['fragments'] if f['pid'] in {q['pid'] for q in quotes}}
    ensure(len(source)==2,'Check source spans')
    if not CASE.exists():
        tasks=[]
        for tag,blocks in [('quote',[q['quote'] for q in quotes]),('source',[source[k] for k in sorted(source)])]:
            for n in range(1,len(blocks)+1):
                for perm in permutations(range(len(blocks)),n):
                    txt=prompt('detectiveqa',job['query'],[blocks[i] for i in perm])
                    h=hashlib.sha256(txt.encode('utf8')).hexdigest()
                    if h not in prev:add_prompt(CASE,txt)
                    tasks.append({'form':tag,'order':[i+1 for i in perm],'prompt':h})
        seal(CASE,{'status':'One selected development case. Post-hoc diagnostic, no tuning.',
                   'design':'Try all ordered non-empty subsets of three verbatim quotations and all ordered subsets of the two full visible source paragraphs. Reuse previously sealed identical prompts.'},
             tasks,[Path(__file__),DIR/'outputs.lock.json',READER/'outputs.lock.json',SELECT/'outputs.lock.json',SITE/'answers.lock.json'])
    run_offline(CASE)
    pc,tasks,new=checked_outputs(CASE)
    records={**prev,**new}
    key=next(v['answer'] for v in rows(ROOT/'data/restricted/dev_gold.jsonl') if v['qid']==ID)
    def hit(h):
        x=records[h]
        ensure(x['stop']=='end' and x['answer'].strip() in ['A','B','C','D'],'Unexpected response format')
        return int(x['answer'].strip()==key)
    cells=[{'form':t['form'],'order':t['order'],'correct':hit(t['prompt'])} for t in tasks]
    report={'design':pc['design'],'new_calls':len(new),'output_lock':sha(CASE/'outputs.lock.json'),
            'no_evidence_correct':hit(cjob['arms']['none']['prompt']),'C_correct':hit(cjob['arms']['C']['prompt']),
            'conditions':cells}
    unchanged_or_new(ROOT/'reports/quote_case_20261219.json',report)
    print('All permutations',[(c['form'],c['order'],c['correct']) for c in cells])
    print('New local calls',len(new))
if __name__=='__main__':main()
