"""Import only confirmed verification records and compare fixed AI arms, locally.

With no file arguments the report contains the AI-only comparisons and no
human observations. The initial and independent AI judgments stay private.
"""
from pathlib import Path
from collections import Counter
import argparse
import json
from build_fast_review import packet,SLOTS
from assisted_revision import LOCK,BATCH
from assisted_allocation import BASE,PLAN,ROOT,FIELDS
from import_study_reviews import select_exports,three_raters,unique_fields
from prepare_study_reviews import NAMES,errors
from study_packets import body,compact_review
from study_transport import ensure,read,write,sha,locked,hash_obj
from review_outcomes import compare,unchanged_or_new

def subset(mapping,keys):
    return {k:mapping[k] for k in keys if k in mapping}

def verify_arms(payload,links,plan):
    _,_,oldts,oldrecs=locked(NAMES['formal'])
    cold={t['id']:t for t in oldts}
    aliases={v['source']:k for k,v in links.items()}
    drafts={r:payload['cards'][k]['draft'] for r,k in aliases.items()}
    independent={};revision={};problems=Counter()
    for r,m in plan['keys'].items():
        t=cold[m['pro_id']]
        ensure(compact_review(t,drafts[r])==payload['cards'][aliases[r]],'Divergent human prompt')
        rec=oldrecs[t['id']]
        bad=errors(t,rec)
        if not bad:independent[r]=rec['parsed']
        problems.update('independent_'+k for k in bad)
    path,protocol,ts,recs=locked(BATCH)
    ensure(protocol['source_hashes'][LOCK.relative_to(ROOT).as_posix()]==sha(LOCK),'Wrong draft')
    ensure({t['meta']['alias'] for t in ts}==set(plan['shared_start']) and len(ts)==20,'Pairing drift')
    for t in ts:
        r=t['meta']['alias']
        orig=body(cold[plan['keys'][r]['pro_id']])
        shown=body(t)
        ensure(shown=={**orig,'item_id':t['id'],'initial_review':drafts[r]},'Unequal intervention')
        rec=recs[t['id']]
        bad=errors(t,rec)
        if not bad:revision[r]=rec['parsed']
        problems.update('revision_'+k for k in bad)
    return drafts,independent,revision,dict(problems)

def validated_exports(exports,payload,links):
    for obj in exports:
        ensure(isinstance(obj,dict) and obj.get('reviewer') in SLOTS,'Wrong reviewer')
        ensure(isinstance(obj.get('records'),dict) and
               set(obj['records'])<=set(payload['orders'][obj['reviewer']]),'Out-of-slot record')
    return select_exports(exports,payload,links)

def ownership(votes,plan):
    # First 20 are owners even when multiple verifiers reviewed an item.
    owners={k:s for s,order in plan['order'].items() for k in order[:20]}
    ensure(len(owners)==60,'Primary ownership changed')
    return {k:votes[s][k] for k,s in owners.items() if k in votes.get(s,{})}

def changes(base,a,b,fields):
    ids=sorted(base.keys() & a.keys() & b.keys())
    def profile(keys):
        table=Counter()
        for r in ids:
            x,y,z=[tuple(m[r][k] for k in keys) for m in (base,a,b)]
            table[('neither' if x==y==z else 'first_only' if x==z else 'second_only' if x==y
                   else 'both_same' if y==z else 'both_different')]+=1
        return {k:table[k] for k in ('neither','first_only','second_only','both_same','both_different')}
    return {'paired':len(ids),'joint':profile(fields),'by_field':{k:profile([k]) for k in fields},
            'agreement':compare(subset(a,ids),subset(b,ids),fields)}

def method_rates(values,plan):
    result={}
    for m in 'ABC':
        v=[s for k,s in values.items() if plan['keys'][k]['condition']==m]
        result[m]={'n':len(v),'counts':{f:dict(sorted(Counter(r[f] for r in v).items())) for f in FIELDS}}
    return result

def summary(plan,collected,drafts,independent,revision,problems):
    votes={s:v for s,(_,v,_) in collected.items()}
    primary=ownership(votes,plan)
    shared={s:subset(v,plan['overlap']) for s,v in votes.items()}
    anchors=set(plan['shared_start'])
    total=sum(len(v) for v in votes.values())
    complete=len(primary)==60 and total==72
    result={'design':'Amended method-masked assisted verification. No independent unassisted human arm completed here.',
            'scope':{'unique_responses':60,'planned_actions':72,'planned_shared':6,'paired_AI_planned':20},
            'received':{'confirmed':total,'primary':len(primary),'extra':total-len(primary),
                        'slots_complete':sum(len(v)==24 for v in votes.values()),'complete':complete},
            'automatic':{'agent_initial':len(drafts),'independent_AI':len(independent),'AI_revision':len(revision),
              'schema_or_id_failures':problems,
              'initial_vs_independent':compare(drafts,independent),
              'initial_vs_AI_revision':compare(drafts,revision),
              'same_items_initial_vs_independent':compare(subset(drafts,anchors),independent),
              'independent_vs_revision':compare(independent,revision),
              'AI_only_changes_first_independent_second_revision':changes(drafts,subset(independent,anchors),revision,FIELDS)},
            'human':None,
            'cautions':['Changes are not measures of correctness. Neither reviewer is ground truth.',
                        'The same suggestion may anchor both correction branches. The independent arm lacks that suggestion.',
                        'Only the primary owner counts for a response. Shared checks only describe agreement on six replies.',
                        'Shared-start predictions compare one response per question. No data from the earlier 36 or optional 80 enter these counts.']}
    if total:
        result['human']={'primary_vs_initial':compare(primary,drafts),
             'primary_vs_independent':compare(primary,independent),
             'shared_start_first_human_second_AI':changes(drafts,subset(primary,anchors),revision,FIELDS),
             'shared_start_historical_four':changes(drafts,subset(primary,anchors),revision,FIELDS[:-1]),
             'extra_check_descriptive':{k:three_raters(shared,k) for k in FIELDS},
             'primary_by_method':method_rates(primary,plan)}
    return result

def append_local(data,payload,links,plan,exports,arms):
    from local_assisted_revision import local_assessments,RUN
    drafts,independent,pro,_=arms
    local,bad=local_assessments(payload,links)
    data['automatic'].update({
        'local_AI_revision':len(local),'local_invalid':bad,
        'local_lock_sha256':sha(RUN/'outputs.lock.json'),
        'initial_vs_local_revision':compare(drafts,local),
        'local_revision_vs_Pro_revision':compare(local,pro),
        'local_revision_vs_independent':compare(local,independent),
        'AI_only_changes_first_local_second_Pro':changes(drafts,local,pro,FIELDS)})
    data['cautions'].append('The full 60-case local correction was added after the Pro results. It uses the same visible suggestions, with a five-label-only response format. Its results stay separate from the Pro subset.')
    if data['human'] is not None:
        primary=ownership({s:v for s,(_,v,_) in exports.items()},plan)
        data['human'].update({'all_available_first_human_second_local':changes(drafts,primary,local,FIELDS),
              'local_on_Pro_subset_first_human_second_local':changes(drafts,subset(primary,set(pro)),local,FIELDS),
              'local_fields_historical_four':changes(drafts,primary,local,FIELDS[:-1])})
    return data

def load_exports(files,payload=None,originals=None):
    """Accept both individual JSON exports and marked Markdown in a single batch."""
    result=[]
    for f in files:
        if f.suffix.lower() in ('.md','.markdown') or f.name.lower().endswith('.md.txt'):
            from team_markdown import load_markdown
            if payload is None:payload=packet()[0]
            content=f.read_bytes()
            obj=load_markdown(f,payload)
            ensure(content==f.read_bytes(),'复核表正在修改，请保存后再汇总。')
            if originals is not None:originals.append((obj['reviewer'],content))
        else:
            obj=json.loads(f.read_text(encoding='utf-8-sig'),object_pairs_hook=unique_fields)
        result.append(obj)
    return result

def retain_markdown(dest,originals):
    from hashlib import sha256
    if not originals:return
    folder=dest/'markdown'
    folder.mkdir(exist_ok=True)
    for slot,content in originals:
        path=folder/(slot+'_'+sha256(content).hexdigest()+'.md')
        if not path.exists():
            with path.open('xb') as f:f.write(content)
        ensure(path.read_bytes()==content,'原始 Markdown 归档冲突。')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',nargs='*',type=Path)
    p.add_argument('--archive',action='store_true',help='Store checked local copies in a new hash-named directory')
    p.add_argument('--complete',action='store_true',help='Fail unless all 72 confirmations are present')
    args=p.parse_args()
    payload,links,d=packet()
    originals=[]
    exports=validated_exports(load_exports(args.files,payload,originals),payload,links)
    arms=verify_arms(payload,links,d)
    data=append_local(summary(d,exports,*arms),payload,links,d,exports,arms)
    if args.complete and not data['received']['complete']:
        counts=', '.join(f'{s} {len(exports[s][1]) if s in exports else 0}/24' for s in SLOTS)
        raise ValueError('Incomplete. 请核对未勾选的条目。'+counts)
    if args.archive:
        ensure(exports and data['received']['confirmed']>0,'Refusing to archive an empty human run')
        distinct={s:obj for s,(obj,_,_) in exports.items()}
        dest=BASE/'human'/hash_obj(distinct)[:24]
        dest.mkdir(exist_ok=True,parents=True)
        retain_markdown(dest,originals)
        for s,obj in distinct.items():unchanged_or_new(dest/(s+'.json'),obj)
        unchanged_or_new(dest/'summary.json',data)
        from team_review_report import save
        report_file=save(dest,data,distinct)
        unchanged_or_new(dest/'receipt.json',{'chinese_summary':sha(report_file),'batch':payload['batch'],'plan':sha(PLAN),'drafts':sha(LOCK),
           'human_exports':{s:sha(dest/(s+'.json')) for s in distinct},'report':sha(dest/'summary.json')})
        print('Archived',dest.relative_to(ROOT),'Chinese table',report_file.name)
    elif not args.files:
        unchanged_or_new(BASE/'automatic_all_models.json',data)
    print(json.dumps(data['received'],ensure_ascii=False))
    for label in ('initial_vs_independent','initial_vs_AI_revision','same_items_initial_vs_independent','independent_vs_revision','initial_vs_local_revision','local_revision_vs_Pro_revision'):
        v=data['automatic'][label]
        print(label,v['all_agree'],'/',v['paired'],'full agreement;',v['field_agreements'],'/',v['field_total'],'fields')
    if data['human']:
        all60=data['human']['all_available_first_human_second_local']
        print('All available cases, human first and local AI second',all60['paired'],all60['joint'])
        v=data['human']['shared_start_first_human_second_AI']
        print('Shared initial judgments, human first and AI second',v['paired'],v['joint'])

if __name__=='__main__':main()
