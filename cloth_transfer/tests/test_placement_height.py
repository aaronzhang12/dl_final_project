import json,sys,unittest
from pathlib import Path
from cloth_transfer.control.task_screen import batch_plan,variants
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from oscar_task_campaign import reserve

class PlacementHeightTests(unittest.TestCase):
    def test_only_setup_height_changes_and_budget_cannot_repeat(self):
        old={c['variant']:c for c in variants('hanging_laydown')}
        plan=batch_plan('placement_height')
        self.assertEqual(len(plan),8)
        self.assertEqual({c['hang_height'] for c in plan},{.42})
        for c in plan:
            for k,v in old[c['variant']].items():
                if k!='hang_height':self.assertEqual(c[k],v)
        ledger=dict(id='placement-height-v1',approved_code='a'*40,budget=dict(jobs=1,episodes=8),batches=[])
        e=reserve(ledger,'placement_height')
        self.assertEqual(e['reserved_gpu_minutes'],10)
        from cloth_transfer.orchestration import submission_script
        script=submission_script(ledger,e)
        self.assertIn('--time=00:10:00',script)
        self.assertIn('--mem=32G',script)
        self.assertEqual(e['plan'],json.loads((ROOT.parent/e['plan_path']).read_text()))
        with self.assertRaises(ValueError):reserve(ledger,'placement_height')
