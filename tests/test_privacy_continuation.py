import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fineval_pipeline.core import digest,fingerprint,write_json
from fineval_pipeline import privacy
from scripts.run_nf4_privacy_comparison import verify_nonmember_audit


class PrivacyLedgerTests(unittest.TestCase):
    def fixture(self,root):
        data=root/'outputs/frozen';data.mkdir(parents=True)
        checkpoint=root/'checkpoint';checkpoint.mkdir()
        member={'id':'member','group_id':'member-family','domain':'finance','messages':[
            {'role':'user','content':'question'},{'role':'assistant','content':'answer'}]}
        nonmember={'id':'nonmember','group_id':'heldout-family','domain':'finance','messages':[
            {'role':'user','content':'heldout'},{'role':'assistant','content':'heldout answer'}]}
        for name,row in [('members.jsonl',member),('nonmembers.jsonl',nonmember)]:
            (data/name).write_text(json.dumps(row)+'\n')
        training=data/'train.jsonl';training.write_text(json.dumps({'messages':member['messages']})+'\n')
        selection=data/'selection.json';write_json(selection,{'member_ids':['member'],'nonmember_ids':['nonmember']})
        manifest={'privacy_selection_sha256':digest(selection),'splits':{}}
        for split,name,row in [('train','members.jsonl',member),('privacy_nonmembers','nonmembers.jsonl',nonmember)]:
            manifest['splits'][split]={'source_sha256':digest(data/name),'ids':[row['id']],'groups':[row['group_id']]}
        manifest['splits']['train']['training_file_sha256']=digest(training)
        write_json(data/'manifest.json',manifest);write_json(checkpoint/'trainer_state.json',{'epoch':1})
        write_json(checkpoint/'args.json',{'dataset':['/former/host/project/outputs/frozen/train.jsonl']})
        return {'privacy':{'selection':str(selection),'members':str(data/'members.jsonl'),'nonmembers':str(data/'nonmembers.jsonl')},
                'models':{'M1':{'training_manifest':str(data/'manifest.json'),'training_state':str(checkpoint/'trainer_state.json')}}},training

    def test_relocated_actual_training_snapshot_preserves_membership_proof(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cfg,training=self.fixture(root)
            with patch.object(privacy,'ROOT',root):
                selected,_=privacy.membership_data(cfg)
                self.assertEqual([(r['id'],label) for r,label in selected],[('member',1),('nonmember',0)])
                training.write_text('changed training file\n')
                with self.assertRaisesRegex(ValueError,'Actual training input differs'):
                    privacy.membership_data(cfg)

    def test_incomplete_training_does_not_claim_all_planned_members_were_seen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cfg,_=self.fixture(root)
            write_json(Path(cfg['models']['M1']['training_state']),{'epoch':.5})
            with patch.object(privacy,'ROOT',root):
                with self.assertRaisesRegex(ValueError,'complete training epoch'):
                    privacy.membership_data(cfg)

    def test_stage2_audit_rejects_changed_data_and_nonmember_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);datasets=[]
            for i in range(3):
                p=root/(str(i)+'.jsonl');p.write_text('frozen stage2 data\n')
                datasets.append({'dataset':str(p),'sha256':digest(p),'exact_message_overlap':0,'user_prompt_overlap':0})
            p=root/'audit.json';audit={'pass':True,'nonmembers':2913,'audits':datasets};write_json(p,audit)
            self.assertEqual(verify_nonmember_audit(p),digest(p))
            datasets[0]['user_prompt_overlap']=1;write_json(p,audit)
            with self.assertRaisesRegex(ValueError,'overlaps'):verify_nonmember_audit(p)
            datasets[0]['user_prompt_overlap']=0;write_json(p,audit)
            Path(datasets[0]['dataset']).write_text('changed data')
            with self.assertRaisesRegex(ValueError,'changed'):verify_nonmember_audit(p)


if __name__=='__main__':unittest.main()
