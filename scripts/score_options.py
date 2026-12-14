"""Join development labels only after the retrieval, prompt and model locks."""
import random
from collections import Counter
from prepare_option_dev import (ROOT,FOLDER,FORMAT,LABEL,INPUT,design,original,KEYS,read,write,sha,ensure,rows,verify)
from route_options import READER,OUT,get_ranks
from offline_probe import checked_outputs
from option_summary import REPORT,summarize
from cross_dataset import coverage
from selector_dev import ordinary

def stats(ids,replies,label):
    ensure(len(ids)==4 and len(set(ids))==4 and label in tuple(KEYS),'Order count')
    outcomes=[];tokens=0
    for j,h in enumerate(ids):
        v=replies[h]
        tokens+=v['prompt_tokens']
        a=(v['answer'] or '').strip()
        outcomes.append(original(a,j) if v['stop']=='end' and not v['utf8_error'] else None)
    return {'hits':outcomes.count(label),'original':int(outcomes[0]==label),'valid':4-outcomes.count(None),
            'stable':None not in outcomes and len(set(outcomes))==1,'tokens':tokens}

def generate():
    d=design();ranks=get_ranks()
    protocol,cells,res=checked_outputs(READER)
    ensure(protocol['design']['controlled_by']==sha(FORMAT) and sha(LABEL)==d['gold_sha256'],'Label or queue drift')
    verify(True)
    gold={v['qid']:v for v in rows(LABEL)}
    paras={qid:p for g,qid,_,p,_ in ordinary() if g=='detectiveqa'}
    ref={v['qid']:v['gold_pids'] for v in rows(ROOT/'data/restricted/dev_gold.jsonl')}
    anonymous=[]
    for cell,q in zip(cells,rows(INPUT),strict=True):
        qid=q['qid'];v=ranks[qid]
        ensure(qid==cell['qid'],'Bad alignment')
        out={'dataset':q['dataset'],'hard':gold[qid]['difficult'],'changed':len(set(v['H'])-set(v['C'])),
             'leaders':len(set(v['leaders'].values()))}
        for k,ids in cell['arms'].items():out[k]=stats(ids,res,gold[qid]['answer'])
        if q['dataset']=='detectiveqa':
            blocks=read(OUT/v['file'])
            out['gold_count']=len(set(ref[qid]))
            out['full']={arm:coverage([blocks[i] for i in v[arm]],ref[qid],paras[qid])['full_support_count']
                         for arm in ('C','H')}
        anonymous.append(out)
    random.Random(422117).shuffle(anonymous)
    obj={'design_sha256':sha(FORMAT),'local_output_sha256':sha(READER/'outputs.lock.json'),
         'settings':{k:v for k,v in d.items() if k not in ('controls','prior_articles','ordinary_sha256','gold_sha256')},
         'model':protocol['model'],'model_sha256':protocol['model_sha256'],'distinct_prompts':len(res),
         'logical_cells':sum(len(x['arms'])*4 for x in cells),'termination_counts':dict(Counter(r['stop'] for r in res.values())),
         'anonymous':anonymous,'summary':summarize(anonymous)}
    if REPORT.exists():ensure(read(REPORT)==obj,'Score changed')
    else:write(REPORT,obj)
    print('Scored',len(cells),'questions',len(res),'prompts',sha(REPORT))

if __name__=='__main__':generate()
