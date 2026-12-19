"""Post-lock joins for the citation reading probe. Never writes source labels."""
import random
from collections import Counter
from quote_reading_dev import BASE,PLAN,ROOT,SELECT,READER,verified,checked_outputs,SITE,read,rows,sha,ensure
from selector_dev import CROSS,MU,DEST,verify
from run_local_reader import locked_answers
from score_local_reader import score
from quote_summary import summarize,REPORT
from review_outcomes import unchanged_or_new

def generate():
    plan=verified()
    pc,selected,sout=checked_outputs(SELECT)
    rc,tasks,outputs=checked_outputs(READER)
    historical=locked_answers()
    ensure(rc['model_sha256']==pc['model_sha256']==read(SITE/'design.json')['runtime']['sha256'],'Inconsistent local models')
    prior={r['qid']:r for r in rows(SITE/'arms.jsonl')}
    verify(True)
    gold={r['qid']:r for f in [ROOT/'data/restricted/dev_gold.jsonl',CROSS/'gold.jsonl',DEST/'restricted_gold.jsonl'] for r in rows(f)}
    for r in rows(MU):
        qid='musique:'+r['id']
        if qid in gold:gold[qid].update(answer=r['answer'],aliases=r['answer_aliases'])
    ensure(set(prior)==set(gold)=={r['qid'] for r in tasks} and len(tasks)==156,'Coverage changed')
    table=[]
    for t in tasks:
        ref=gold[t['qid']];group=t['group']
        marked=set(ref.get('gold_pids') or [])
        v={'group':group,'hops':ref.get('hops'),'historic_count':t['historic_count'],'gold_count':len(marked),'arms':{}}
        for tag,arm in t['arms'].items():
            if arm is None:
                x={'valid':False,'em':0,'f1':0.0 if group.startswith('musique') else None,'tokens':None,'touched':0 if marked else None}
            else:
                rec=outputs[arm['prompt']]
                x=score(rec,group,ref)
                x['tokens']=x.pop('prompt_tokens')
                x['touched']=len(set(arm['pids'])&marked) if marked else None
            v['arms'][tag]=x
        for tag in ('C','none'):
            rec=historical[prior[t['qid']]['arms'][tag]['prompt']]
            x=score(rec,group,ref)
            x['tokens']=x.pop('prompt_tokens')
            v['arms'][tag]=x
        table.append(v)
    random.Random(422120).shuffle(table)
    obj={'design':{k:w for k,w in plan.items() if k!='hashes'},'protocol_sha256':sha(PLAN),
         'selection_lock':sha(SELECT/'outputs.lock.json'),'reader_lock':sha(READER/'outputs.lock.json'),
         'model':rc['model'],'model_sha256':rc['model_sha256'],'selector_runs':len(sout),'reader_runs':len(outputs),
         'invalid_selections':dict(Counter(a for t in tasks for a in ['links','rank'] if t['arms'][a] is None)),
         'anonymous':table,'summary':summarize(table)}
    unchanged_or_new(REPORT,obj)
    print('Scored',len(table),'questions',len(sout),len(outputs),'local completions. Invalid selectors',obj['invalid_selections'])

if __name__=='__main__':generate()
