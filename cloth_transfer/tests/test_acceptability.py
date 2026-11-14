import unittest
import numpy as np
from cloth_transfer.analysis.acceptability import fold_diagnostics, transfer, LIMITS

class AcceptanceTests(unittest.TestCase):
    def test_aligned_translated_and_bad_edge(self):
        x,z=np.meshgrid(np.linspace(-.15,.15,48),np.linspace(-.1,.1,32))
        canonical=np.stack([x,np.zeros_like(x),z],axis=-1).reshape(-1,3)
        grid=np.arange(1536).reshape(32,48)
        folded=canonical.copy(); folded[grid[:,:24].ravel()]=canonical[np.flip(grid,axis=1)[:,:24].ravel()]
        good=fold_diagnostics(canonical,folded)
        self.assertEqual(good['edge_p95'],0)
        shifted=fold_diagnostics(canonical,folded+[.03,0,0])
        self.assertAlmostEqual(shifted['pair_mean'],0)
        self.assertAlmostEqual(shifted['stationary_mean'],.1)
        folded[grid[:,0],0]+=.03
        bad=fold_diagnostics(canonical,folded)
        self.assertGreater(bad['edge_p95'],bad['pair_mean'])
        self.assertGreater(bad['corner_max'],0)

    def test_no_passing_action_abstains_and_failed_transfer_not_saving(self):
        limits={k:v[1] for k,v in LIMITS.items()}
        rows=[]
        for m in ('a','b'):
            for d in (2.,3.):
                for r in (0,1):
                    metrics={k:0 for k in limits};metrics['footprint_iou']=1
                    if m=='b' or (d==2 and r==1): metrics['pair_mean']=1
                    rows.append(dict(material=m,duration=d,repeat=r,metrics=metrics))
        result=transfer(rows,limits,0)
        self.assertIsNone(result['selected']['b'])
        self.assertEqual(result['selected']['a'],2.)
        self.assertEqual(result['selected_pass_count'],0)
        self.assertIsNone(result['all_material_saving'])
