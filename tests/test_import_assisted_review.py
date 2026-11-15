"""Synthetic adversarial exports; no private review data is loaded."""
import copy
import sys
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import import_assisted_review as importer
from import_assisted_review import validate_export

class ImportReviewTests(unittest.TestCase):
    def setUp(self):
        rating={'answer_support':'full','explanation_support':'full','citation_entailment':'full','possible_question_issue':'no'}
        row={'decision':'accepted','confirmed_at':'2026-11-12T00:00:00.000Z','confirmed_by':'operator','human_ratings':rating,'draft_ratings':rating,'human_note':'','history':[{'action':'accepted','at':'2026-11-12T00:00:00.000Z','actor':'operator','ratings':rating,'note':''}]}
        ids=[f'case{n:02d}_{v}' for n in range(1,13) for v in 'XYZ']
        self.suggestions={'reviewer_type':'AI','items':[dict(item_id=i,**rating) for i in ids]}
        self.manifest={'items':ids,'ai_draft_sha256':'draft'}
        self.template={'schema_version':2,'review_mode':'ai_assisted_human_verification','reviewer_role':'exporter','independent_blind_review':False,'ai_draft_sha256':'draft','packet_manifest_sha256':'packet','reviewer':'','exported_utc':None,'status':'not_started','items':{i:copy.deepcopy(row) for i in ids}}
        self.data=copy.deepcopy(self.template)
        self.data.update(reviewer='operator',exported_utc='2026-11-13T00:00:00Z',status='verified',counts={'confirmed':36,'uncertain':0,'pending':0},ai_suggestions=copy.deepcopy(self.suggestions))
        self.row=self.data['items'][ids[0]]
    def check(self):
        return validate_export(self.data,self.template,self.suggestions,self.manifest,'packet')
    def test_complete(self):
        self.assertEqual(self.check()[0]['confirmed'],36)
    def test_hash_mismatch(self):
        self.data['packet_manifest_sha256']='wrong'
        with self.assertRaises(ValueError):self.check()
    def test_unknown_fields(self):
        for target in (self.data,self.row,self.row['history'][0]):
            target['extra']=True
            with self.assertRaises(ValueError):self.check()
            del target['extra']
    def test_suggestions_changed(self):
        self.data['ai_suggestions']['items'][0]['answer_support']='none'
        with self.assertRaises(ValueError):self.check()
    def test_status_cannot_establish_completion(self):
        self.row.update(decision=None,human_ratings=None,confirmed_at=None,confirmed_by=None,history=[])
        with self.assertRaises(ValueError):self.check()
        self.data.update(status='in_progress',counts={'confirmed':35,'pending':1,'uncertain':0})
        self.assertEqual(self.check()[0]['pending'],1)
    def test_actor_mismatch(self):
        self.row['confirmed_by']='other'
        with self.assertRaises(ValueError):self.check()
    def test_edit_without_reconfirmation(self):
        self.row['history'].append(dict(self.row['history'][0],action='edited_after_decision'))
        with self.assertRaises(ValueError):self.check()
    def test_final_note_differs_from_confirmation(self):
        self.row['human_note']='new note'
        with self.assertRaises(ValueError):self.check()
    def test_corrected_decision_must_differ(self):
        self.row['decision']='corrected'
        with self.assertRaises(ValueError):self.check()
    def test_missing_id(self):
        self.data['items'].pop('case12_Z')
        with self.assertRaises(ValueError):self.check()
    def test_import_verifies_metrics_before_writing(self):
        # Stub the new verifier: unit tests never read real gold or real exports.
        with TemporaryDirectory() as temp:
            root=Path(temp)
            run=root/'run'
            run.mkdir()
            (run/'answer_metrics.jsonl').write_text('{"item_id":"synthetic"}\n',encoding='utf-8')
            manifest=dict(self.manifest,ai_draft_sha256='digest',response_lock_sha256='digest',prior_review_manifest_sha256='digest',question_count=12,item_count=36,initial_human_confirmations=0,independent_blind_review=False)
            suggestions=dict(self.suggestions,requested_model='synthetic')
            draft=dict(suggestions)
            values=[manifest,self.template,suggestions,draft,self.data]
            with patch.object(importer,'read',side_effect=values), patch.object(importer,'sha',return_value='digest'), patch.object(importer,'load_draft'), patch.object(importer,'validate_export',return_value=({'confirmed':36}, {'operator'})), patch.object(importer,'verify_metrics',side_effect=ValueError('synthetic score mismatch')) as verify:
                with self.assertRaisesRegex(ValueError,'synthetic score mismatch'):
                    importer.import_review(root/'source.json',run,root/'packet',root/'output',root/'report.json')
                verify.assert_called_once_with(run,[{'item_id':'synthetic'}])
            self.assertFalse((root/'output').exists())
            self.assertFalse((root/'report.json').exists())

    def test_bad_timestamp(self):
        self.row['history'][0]['at']='yesterday'
        with self.assertRaises(ValueError):self.check()

if __name__=='__main__':unittest.main()
