import copy
import sys
import unittest
from pathlib import Path
from cloth_transfer import orchestration as ops
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from oscar_learning_campaign import reserve, approve_repair


class LearningCampaignTests(unittest.TestCase):
    def test_budget_review_resources_and_no_retries(self):
        ledger=dict(id='learning-v1',approved_code='a'*40,budget=dict(jobs=2,minutes=[10,20],episodes=8,memory_gib=32,gpus_per_job=1),batches=[])
        with self.assertRaises(ValueError):
            reserve(ledger,'learning')
        first=reserve(ledger,'probes')
        self.assertEqual(first['episodes'],8)
        self.assertIn('--time=00:10:00',ops.submission_script(ledger,first))
        with self.assertRaises(ValueError):
            reserve(ledger,'learning')
        first.update(state='COLLECTED',reviewed='fixture',job_id='1234')
        second=reserve(ledger,'learning')
        self.assertIn('--time=00:20:00',ops.submission_script(ledger,second))
        self.assertIn('CLOTH_PROBE_JOB=1234',ops.submission_script(ledger,second))
        self.assertEqual(sum(x['reserved_gpu_minutes'] for x in ledger['batches']),30)
        for stage in ('probes','learning'):
            with self.assertRaises(ValueError):
                reserve(ledger,stage)
        changed=copy.deepcopy(second)
        changed['reserved_gpu_minutes']=40
        with self.assertRaises(ValueError):
            ops.submission_script(ledger,changed)

class RepairTests(unittest.TestCase):
    def test_one_explicit_extra_job_preserves_failed_attempt(self):
        ledger=dict(id='learning-v1',approved_code='a'*40,budget=dict(jobs=2,minutes=[10,20],episodes=8,memory_gib=32,gpus_per_job=1),batches=[])
        probe=reserve(ledger,'probes')
        probe.update(state='COLLECTED',reviewed='fixture',job_id='9016746')
        failed=reserve(ledger,'learning')
        failed.update(state='REVIEW_REQUIRED',slurm_state='FAILED',job_id='9017010')
        with self.assertRaises(ValueError):
            reserve(ledger,'learning')
        approve_repair(ledger,'Aaron','Explicit one-job Python repair','b'*40)
        retry=reserve(ledger,'learning')
        self.assertEqual(retry['retry_of'],'9017010')
        self.assertEqual(retry['probe_job'],'9016746')
        self.assertEqual(failed['commit'],'a'*40)
        self.assertEqual(sum(e['reserved_gpu_minutes'] for e in ledger['batches']),50)
        with self.assertRaises(ValueError):
            reserve(ledger,'learning')
        with self.assertRaises(ValueError):
            approve_repair(ledger,'Aaron','again','c'*40)


if __name__=='__main__':
    unittest.main()
