import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import requests
from answer_api import canonical_sha, sha, run_api, usage_cost, totals, validate_ledger, execution_identity

class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.run=self.root/'runs'/'pilot'
        self.run.mkdir(parents=True)
        for name in ['src/answer_api.py','scripts/run_answer_api.py','src/answer_diagnostic.py']:
            dest=self.root/name; dest.parent.mkdir(exist_ok=True); dest.write_text('synthetic fixture')
        source_files={'data/processed/dev_inputs.jsonl':json.dumps({'qid':'q','question':'synthetic','options':None})+'\n','runs/cross_dataset_dev_20261111_01/prepared/inputs.jsonl':'','configs/split.json':json.dumps({'dev_ids':['q']})}
        for name,content in source_files.items():
            dest=self.root/name; dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(content)
        self.source_hashes={name:sha(self.root/name) for name in source_files}
        self.body={'model':'deepseek-flash','messages':[{'role':'system','content':'synthetic fixture'},{'role':'user','content':json.dumps({'item_id':'s1','question':'synthetic','options':None,'evidence':[]})}],'temperature':0,'thinking':{'type':'disabled'},'max_tokens':512,'response_format':{'type':'json_object'},'stream':False}
        self.req={'request_id':'s1','qid':'q','dataset':'detectiveqa','condition':'N','phase':'smoke','body':self.body,'request_sha256':canonical_sha(self.body)}
        (self.run/'requests.jsonl').write_text(json.dumps(self.req)+'\n',encoding='utf8')
        (self.run/'items.jsonl').write_text(json.dumps({'request_id':'s1','item':{'item_id':'s1','question':'synthetic','options':None,'evidence':[]}})+'\n',encoding='utf8')
        self.protocol={'status':'development_api_pilot_frozen','provider':'deepseek','base_url':'https://api.deepseek.com','model':'deepseek-flash','source_split':'dev','max_attempts':800,'project_budget_cny':300,'pilot_budget_cny':10,'reserve_cny_per_attempt':5,'max_tokens':512,'pricing':{'currency':'CNY','input_cache_hit_per_million':.04,'input_cache_miss_per_million':2,'output_per_million':8},'prepared_hashes':{n:sha(self.run/n) for n in ['requests.jsonl','items.jsonl']},'source_hashes':self.source_hashes,'gold_hashes':{'DO_NOT_READ':'0'*64},'smoke_request_ids':['s1']}
        self.freeze()
        self.response={'model':'reported-model','choices':[{'finish_reason':'stop','message':{'content':json.dumps({'item_id':'s1','answer':None,'abstain':True,'evidence_sufficient':'no','citations':[],'brief_reason':'insufficient'})}}],'usage':{'prompt_tokens':10,'prompt_cache_hit_tokens':2,'prompt_cache_miss_tokens':8,'completion_tokens':4}}
        self.post=Mock(return_value=Mock(status_code=200,json=Mock(return_value=self.response)))
        self.env=patch.dict('os.environ',{'DEEPSEEK_API_KEY':'synthetic-test-token'})
        self.env.start()
        self.addCleanup(self.env.stop)
    def freeze(self):
        (self.run/'protocol.json').write_text(json.dumps(self.protocol),encoding='utf8')
        (self.run/'input.lock.json').write_text(json.dumps({'protocol_sha256':sha(self.run/'protocol.json')}),encoding='utf8')
    def call(self,execute=True):
        return run_api(self.root,'pilot',execute=execute,post=self.post)
    def ledger(self):
        return [json.loads(s) for s in (self.root/'budget'/'answer_api_ledger.jsonl').read_text().splitlines()]
    def test_dry_run_no_key_network_or_mutation(self):
        with patch.dict('os.environ',{},clear=True): self.call(False)
        self.post.assert_not_called()
        self.assertFalse((self.root/'budget').exists())
        self.assertFalse((self.run/'outputs').exists())
    def test_missing_key(self):
        with patch.dict('os.environ',{},clear=True), self.assertRaises(ValueError): self.call()
        self.post.assert_not_called()
    def test_tamper(self):
        (self.run/'requests.jsonl').write_text('{}')
        with self.assertRaises(ValueError): self.call()
        self.post.assert_not_called()
    def test_valid_resume_and_no_redirect(self):
        self.call(); self.call()
        self.assertEqual(self.post.call_count,1)
        self.assertFalse(self.post.call_args.kwargs['allow_redirects'])
        result=json.loads((self.run/'outputs/s1.json').read_text())
        self.assertIsNone(result['system_fingerprint'])
        self.assertEqual(result['response_model'],'reported-model')
        self.assertAlmostEqual(totals(self.ledger())[1],.00004808)
        self.assertTrue((self.run/'smoke.responses.lock.json').exists())
    def test_unknown_usage_errors_reserve_and_stop(self):
        for mode in ['429','network','usage']:
            with self.subTest(mode=mode):
                # Reset only synthetic fixture to isolate each failure.
                import shutil
                shutil.rmtree(self.root/'budget',ignore_errors=True)
                shutil.rmtree(self.run/'outputs',ignore_errors=True)
                if mode=='429': self.post=Mock(return_value=Mock(status_code=429,json=lambda:{'error':'limited'}))
                elif mode=='network': self.post=Mock(side_effect=requests.ConnectionError('synthetic'))
                else:
                    self.response['usage']={}
                    self.post=Mock(return_value=Mock(status_code=200,json=lambda:self.response))
                with self.assertRaises(ValueError): self.call()
                with self.assertRaises(ValueError): self.call()
                self.assertEqual(self.post.call_count,1)
                self.assertEqual(totals(self.ledger()),(1,5.0))
    def test_invalid_json_settles_known_usage_no_retry(self):
        self.response['choices'][0]['message']['content']='bad-json'
        with self.assertRaises(ValueError): self.call()
        with self.assertRaises(ValueError): self.call()
        self.assertEqual(self.post.call_count,1)
        self.assertLess(totals(self.ledger())[1],5)
        self.assertFalse((self.run/'smoke.responses.lock.json').exists())
    def test_budget_reserves_before_network(self):
        budget=self.root/'budget'; budget.mkdir()
        (budget/'answer_api_ledger.jsonl').write_text('\n'.join(json.dumps(e) for e in self.synthetic_ledger(2,5,'pilot'))+'\n')
        (self.run/'execution.lock.json').write_text(json.dumps(execution_identity(self.root,sha(self.run/'protocol.json'))))
        with self.assertRaises(ValueError): self.call()
        self.post.assert_not_called()
    def test_concurrent_lock(self):
        budget=self.root/'budget'; budget.mkdir()
        (budget/'answer_api.lock').write_text('other')
        with self.assertRaises(FileExistsError): self.call()
        self.assertEqual((budget/'answer_api.lock').read_text(),'other')
        self.post.assert_not_called()
    def test_unregistered_output(self):
        (self.run/'outputs').mkdir()
        (self.run/'outputs/s1.json').write_text('{}')
        with self.assertRaises(ValueError): self.call()
        self.post.assert_not_called()
    def synthetic_ledger(self,count,cost,run):
        log=[]
        for i in range(count):
            aid=run+':r'+str(i)
            log.extend([{'event':'reserved','attempt_id':aid,'run_name':run,'request_id':'r'+str(i),'reserved_cny':5,'reservation_is_actual_charge':False,'request_sha256':'0'*64,'protocol_sha256':'0'*64}, {'event':'settled','attempt_id':aid,'upper_estimate_cny':cost,'estimate_is_actual_bill':False,'output_sha256':'0'*64}])
        return log
    def test_project_budget_limit(self):
        budget=self.root/'budget'; budget.mkdir()
        (budget/'answer_api_ledger.jsonl').write_text('\n'.join(json.dumps(e) for e in self.synthetic_ledger(60,5,'other'))+'\n')
        with self.assertRaises(ValueError): self.call()
        self.post.assert_not_called()
    def test_invalid_ledger_rejected(self):
        good=self.synthetic_ledger(1,0,'other')
        invalid=[good+[good[0]],good+[good[1]]]
        for cost in [-1,float('nan'),float('inf')]:
            bad=self.synthetic_ledger(1,cost,'other'); invalid.append(bad)
        for log in invalid:
            with self.assertRaises(ValueError): validate_ledger(log)
    def test_execution_identity_blocks_changed_code(self):
        self.call()
        (self.root/'src/answer_api.py').write_text('changed')
        with self.assertRaises(ValueError): self.call()
        self.assertEqual(self.post.call_count,1)
    def test_missing_response_model(self):
        del self.response['model']
        with self.assertRaises(ValueError): self.call()
        self.assertEqual(self.post.call_count,1)
        self.assertIsNone(json.loads((self.run/'outputs/s1.json').read_text())['response_model'])
    def add_second_request(self):
        import copy
        second=copy.deepcopy(self.req); second['request_id']='s2'; second['condition']='A'
        item={'item_id':'s2','question':'synthetic','options':None,'evidence':[]}
        second['body']['messages'][1]['content']=json.dumps(item)
        second['request_sha256']=canonical_sha(second['body'])
        with (self.run/'requests.jsonl').open('a') as f: f.write(json.dumps(second)+'\n')
        with (self.run/'items.jsonl').open('a') as f: f.write(json.dumps({'request_id':'s2','item':item})+'\n')
        self.protocol['smoke_request_ids'].append('s2')
        self.protocol['prepared_hashes']={n:sha(self.run/n) for n in ['requests.jsonl','items.jsonl']}
        self.freeze()
    def test_backend_change_stops_expansion(self):
        import copy
        for field in ['model','system_fingerprint']:
            with self.subTest(field=field):
                # Each variation uses a fresh synthetic run.
                if (self.root/'budget').exists():
                    import shutil
                    shutil.rmtree(self.root/'budget'); shutil.rmtree(self.run/'outputs')
                    (self.run/'execution.lock.json').unlink()
                if len(self.protocol['smoke_request_ids'])==1: self.add_second_request()
                second=copy.deepcopy(self.response)
                second[field]='changed'
                parsed=json.loads(second['choices'][0]['message']['content']); parsed['item_id']='s2'
                second['choices'][0]['message']['content']=json.dumps(parsed)
                self.post=Mock(side_effect=[Mock(status_code=200,json=lambda:self.response),Mock(status_code=200,json=lambda:second)])
                with self.assertRaises(ValueError): self.call()
                self.assertEqual(self.post.call_count,2)
                result=json.loads((self.run/'outputs/s2.json').read_text())
                self.assertTrue(any('changed' in e for e in result['errors']))
                self.assertFalse((self.run/'smoke.responses.lock.json').exists())
    def test_nondev_question_rejected(self):
        split=self.root/'configs/split.json'; split.write_text(json.dumps({'dev_ids':[]}))
        self.protocol['source_hashes']['configs/split.json']=sha(split); self.freeze()
        with self.assertRaises(ValueError): self.call()
        self.post.assert_not_called()
    def test_global_attempt_limit(self):
        budget=self.root/'budget'; budget.mkdir()
        log=self.synthetic_ledger(800,0,'other')
        (budget/'answer_api_ledger.jsonl').write_text('\n'.join(json.dumps(e) for e in log)+'\n')
        with self.assertRaises(ValueError): self.call()
        self.post.assert_not_called()
    def test_development_requires_smoke(self):
        with self.assertRaises(FileNotFoundError):
            run_api(self.root,'pilot',phase='development',execute=True,post=self.post)
        self.post.assert_not_called()
    def test_output_tamper_dry_run_rejected(self):
        self.call()
        (self.run/'outputs/s1.json').write_text('{}')
        with self.assertRaises(ValueError): self.call(False)
        self.assertEqual(self.post.call_count,1)
    def test_body_sha_checked_even_with_refrozen_file_hash(self):
        self.req['body']['temperature']=1
        (self.run/'requests.jsonl').write_text(json.dumps(self.req)+'\n',encoding='utf8')
        self.protocol['prepared_hashes']['requests.jsonl']=sha(self.run/'requests.jsonl')
        self.freeze()
        with self.assertRaises(ValueError): self.call()
        self.post.assert_not_called()
    def test_usage_rejects_bool_and_inconsistent(self):
        for value in [{'prompt_tokens':True},{'prompt_tokens':1,'prompt_cache_hit_tokens':0,'prompt_cache_miss_tokens':2,'completion_tokens':0}]:
            with self.assertRaises(ValueError): usage_cost(value)

if __name__=='__main__': unittest.main()
