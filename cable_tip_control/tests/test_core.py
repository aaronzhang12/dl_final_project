import json
from pathlib import Path
import unittest
import numpy as np
from cable_tip_control.judge import score
from cable_tip_control.sim import Cable,command,actions
CFG=json.loads((Path(__file__).parents[1]/'configs/pilot.json').read_text())

class JudgeTests(unittest.TestCase):
    def test_between_sample_crossing(self):
        r=score([.3,.5],[[-.1,0],[.1,0]],[0,0]);self.assertAlmostEqual(r['distance_cm'],0)
        self.assertAlmostEqual(r['closest_time'],.4);self.assertAlmostEqual(r['first_entry']['0.05'],.35)
    def test_downward_after_stop(self):
        self.assertTrue(score([.9,1.2],[[0,.1],[0,-.1]],[0,0])['hits']['0.05'])
    def test_stationary_boundary_and_near_miss(self):
        self.assertTrue(score([.3,1.3],[[.05,0],[.05,0]],[0,0])['hits']['0.05'])
        self.assertFalse(score([.3,1.3],[[.051,-.1],[.051,.1]],[0,0])['hits']['0.05'])
    def test_window_clipping(self):
        for times,tip in [([0,.2,.3,1.3],[[-.1,0],[.1,0],[.1,0],[.1,0]]),
                          ([.3,1.3,1.5],[[.1,0],[.1,0],[-.1,0]])]:
            self.assertAlmostEqual(score(times,tip,[0,0])['distance_cm'],10)
        self.assertAlmostEqual(score([.2,.4],[[-.2,0],[0,0]],[-.15,0])['distance_cm'],5)
        self.assertAlmostEqual(score([1.2,1.4],[[0,0],[.2,0]],[.15,0])['distance_cm'],5)
    def test_middle_cannot_trigger(self):
        middle=[[-.1,0],[.1,0]];tip=[[.2,.2],[.2,.3]]
        self.assertTrue(score([.3,.4],middle,[0,0])['hits']['0.05'])
        self.assertFalse(score([.3,.4],tip,[0,0])['hits']['0.05'])

class SceneTests(unittest.TestCase):
    def test_tip_plane_length_and_prefix(self):
        cable=Cable(CFG,.0024,.00008)
        try:
            self.assertAlmostEqual(cable.state()['tip'][2],-.85)
            self.assertAlmostEqual(cable.state()['mid'][2],-.425)
            self.assertEqual(cable.model.nv,20)
            for t in np.linspace(0,.3,151):
                values=[command(t,a,1.02) for a in actions()]
                self.assertLess(max(values)-min(values),1e-14)
            for _ in range(100):cable.step(0)
            self.assertLess(abs(cable.state()['tip'][1]),1e-14)
            self.assertLess(np.linalg.norm(cable.data.qvel),1e-9)
        finally:cable.close()
    def test_workspace_and_targets(self):
        for a in actions():
            for gain in (.98,1.02):
                self.assertAlmostEqual(command(1.3,a,gain),.18+a['A'])
        for x,z in CFG['targets']:
            self.assertGreater(x-.075,.5)

if __name__=='__main__':unittest.main()
