import json,sys,unittest
from pathlib import Path
import numpy as np
from cloth_transfer.control.placement import placement_path,placement_variants
from cloth_transfer.control.task_screen import batch_plan
from cloth_transfer.orchestration import submission_script
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from oscar_task_campaign import reserve

class PlacementGridTests(unittest.TestCase):
    def test_paths_and_moving_release(self):
        starts=[[.146875,.42,-.096875],[.146875,.42,.096875]]
        for c in placement_variants():
            ends=[[-.146875,.025+c['release_height'],z] for z in (-.096875,.096875)]
            p=np.asarray([starts]+placement_path(starts,ends,c,.29375))
            self.assertEqual(len(p),201)
            self.assertTrue(np.allclose(p[-1],ends))
            self.assertLess(np.abs(np.diff(p,axis=0)).max(),.01)
            if c['placement_family']=='sweep':
                self.assertGreater(p[:,0,0].max(),starts[0][0]+.07)
                self.assertTrue(np.all((p[-1,:,0]-p[-2,:,0])/.01 < -.1))
            else:self.assertLess(np.abs((p[-1]-p[-2])/.01).max(),.001)
    def test_review_required_budget_and_manifest(self):
        ledger=dict(id='placement-grid-v1',approved_code='b'*40,budget=dict(jobs=2,episodes=52),batches=[])
        e=reserve(ledger,'placement_sweep_smoke')
        self.assertEqual(e['episodes'],4)
        self.assertIn('--time=00:10:00',submission_script(ledger,e))
        with self.assertRaises(ValueError):reserve(ledger,'placement_grid')
        e.update(state='COLLECTED',reviewed={'evidence':'fixture'})
        f=reserve(ledger,'placement_grid')
        self.assertEqual(f['episodes'],48)
        self.assertIn('--time=00:20:00',submission_script(ledger,f))
        for x in (e,f):self.assertEqual(x['plan'],json.loads((ROOT.parent/x['plan_path']).read_text()))
        with self.assertRaises(ValueError):reserve(ledger,'placement_grid')

    def test_completion_is_exact_and_bounded(self):
        plan=batch_plan('placement_completion')
        self.assertEqual(plan,batch_plan('placement_grid')[34:])
        self.assertEqual(len(plan),14)
        ledger=dict(id='placement-grid-v1',approved_code='b'*40,budget=dict(jobs=3,episodes=66),batches=[
            dict(batch='placement_sweep_smoke',episodes=4,state='COLLECTED',reviewed=True),
            dict(batch='placement_grid',episodes=48,state='REVIEW_REQUIRED')])
        with self.assertRaises(ValueError):reserve(ledger,'placement_completion')
        ledger['completion_approval']={'approved_by':'Aaron'}
        e=reserve(ledger,'placement_completion')
        self.assertEqual(e['episodes'],14)
        self.assertIn('--time=00:10:00',submission_script(ledger,e))
        self.assertEqual(e['plan'],json.loads((ROOT.parent/e['plan_path']).read_text()))
        with self.assertRaises(ValueError):reserve(ledger,'placement_completion')
