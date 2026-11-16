"""Submission guard tests; no remote calls or GPU work."""
import importlib.util,json,math,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('search_campaign',ROOT/'liquid_pouring/scripts/search_campaign.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
class Guards(unittest.TestCase):
 def invoke(self,ledger):
  with tempfile.TemporaryDirectory() as directory:
   base=Path(directory);path=base/'ledger.json';path.write_text(json.dumps(ledger))
   with patch.object(runner,'BASE',base),patch.object(runner,'LEDGER',path),patch.object(runner,'clean'),patch.object(runner.op.Remote,'run',side_effect=AssertionError('Should not contact cluster')),patch.object(sys,'argv',['search_campaign.py','submit','--plan','liquid_pouring/configs/search_angles.json','--evidence','test']):
    runner.main()
 def test_closed(self):
  with self.assertRaisesRegex(ValueError,'Pilot closed'):self.invoke(dict(host='oscar',closed=True,batches=[]))
 def test_job_budget(self):
  with self.assertRaisesRegex(ValueError,'Budget exceeded'):self.invoke(dict(host='oscar',batches=[dict(episodes=1)]*6))
 def test_episode_budget(self):
  with self.assertRaisesRegex(ValueError,'Budget exceeded'):self.invoke(dict(host='oscar',batches=[dict(episodes=230)]))
 def test_unknown_must_resume(self):
  with self.assertRaisesRegex(ValueError,'Resume existing'):self.invoke(dict(host='oscar',batches=[dict(episodes=18,state='SUBMISSION_UNKNOWN')]))
 def test_duplicate(self):
  plan=json.loads((ROOT/'liquid_pouring/configs/search_angles.json').read_text())
  with self.assertRaisesRegex(ValueError,'Duplicate plan'):self.invoke(dict(host='oscar',batches=[dict(episodes=18,state='COLLECTED',reviewed=True,plan_hash=runner.op.digest(plan))]))
 def test_smooth_command_limit(self):
  plan=json.loads((ROOT/'liquid_pouring/configs/search_angles.json').read_text());n=round(plan['ramp']*100)
  for case in plan['cases']:
   values=[math.radians(case['angle'])*(3*(i/n)**2-2*(i/n)**3) for i in range(n+1)]
   self.assertLessEqual(max(abs(b-a) for a,b in zip(values,values[1:])),.015)
if __name__=='__main__':unittest.main()
