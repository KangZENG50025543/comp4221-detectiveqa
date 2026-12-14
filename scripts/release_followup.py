"""Create the anonymized exposure receipts and aggregate AI arm check. No human data."""
from pathlib import Path
import hashlib
from assisted_allocation import PLAN,BASE,ROOT,FIELDS
from assisted_revision import LOCK,BATCH
from import_assisted_team import verify_arms,summary,append_local
from build_fast_review import packet
from study_transport import ensure,sha,read,write,rows,locked
from review_outcomes import unchanged_or_new
from prepare_option_dev import FOLDER,FORMAT
from selector_dev import DEST,SCOUT
from local_assisted_revision import RUN
from offline_probe import checked_outputs

def hashes(s):
    return sorted(hashlib.sha256(str(x).encode()).hexdigest() for x in s)

def main():
    d=read(DEST/'protocol.json')
    q=read(FORMAT)
    active=rows(FOLDER/'ordinary.jsonl')
    mu=rows(DEST/'new_inputs.jsonl')
    rec={'algorithm':'SHA256 of the UTF-8 source key. MuSiQue includes musique: prefix. QuALITY exclusions use article_id, selected items use quality: prefix.',
         'musique':{'file_sha256':d['ordinary']['dataset_scout_20261013/raw/musique/musique_ans_v1.0_dev.jsonl'],
                    'prior':hashes(d['seen_ids']),'sample':hashes(r['qid'] for r in mu)},
         'quality':{'file_sha256':q['quality_dev_sha256'],'prior':hashes(q['prior_articles']),
                    'sample':hashes(r['qid'] for r in active if r['dataset']=='quality')}}
    unchanged_or_new(ROOT/'configs/followup_sources_20261215.json',rec)
    payload,links,plan=packet()
    arms=verify_arms(payload,links,plan)
    auto=append_local(summary(plan,{},*arms),payload,links,plan,{},arms)
    ensure(auto['human'] is None and auto['received']['confirmed']==0,'Private ratings found')
    provider,_,tasks,replies=locked(BATCH)
    peaks=[replies[t['id']]['peak_cny'] for t in tasks]
    _,_,outputs=checked_outputs(RUN)
    item={'analysis':auto['automatic'],'limitations':auto['cautions'],
          'scope':'Only model assessments. No human records included. Changes do not imply a correction of the answer key.',
          'tasks':{'masked_responses':60,'questions':20,'primary_per_person':20,'additional_per_person':4,
                   'shared_items':6,'Pro_matched_revision':20,'local_revision':60},
          'hashes':{'allocation':sha(PLAN),'initial':sha(LOCK),'pro':sha(provider/'responses.lock.json'),
                    'local':sha(RUN/'outputs.lock.json')},
          'additional_pro_attempts':len(read(provider/'responses.lock.json')['attempts']),
          'additional_pro_estimate_cny':round(sum(peaks),8) if None not in peaks else None,
          'local_unique_correction_inputs':len(outputs)}
    unchanged_or_new(ROOT/'reports/assisted_ai_20261215.json',item)
    print('Created source hashes and aggregate-only AI summary',item['additional_pro_attempts'],item['additional_pro_estimate_cny'])

if __name__=='__main__':main()
