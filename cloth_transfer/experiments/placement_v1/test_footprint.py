import unittest
import numpy as np
from footprint import raster,topology,scores

class FootprintTests(unittest.TestCase):
    def test_union_shift_and_fold(self):
        p=np.array([[0.,0],[1.,0],[0.,1],[1.,1]])
        tri=topology(2,2);origin=np.array([0.,0]);shape=(100,200);step=.01
        target=raster(p,tri,origin,shape,step)
        self.assertEqual(target.sum(),10000)
        self.assertEqual(scores(target,target)['iou'],1)
        moved=raster(p+[.5,0],tri,origin,shape,step)
        self.assertAlmostEqual(scores(moved,target)['coverage'],.5)
        self.assertAlmostEqual(scores(moved,target)['outside'],.5)
        self.assertAlmostEqual(scores(moved,target)['iou'],1/3)
        # Two overlapping projected squares cannot receive double coverage.
        duplicate=raster(np.concatenate([p,p]),np.concatenate([tri,tri+4]),origin,shape,step)
        self.assertTrue(np.array_equal(duplicate,target))
        flat=raster(p*np.array([.5,1]),tri,origin,shape,step)
        self.assertEqual(scores(flat,target)['coverage'],.5)

if __name__=='__main__':unittest.main()
