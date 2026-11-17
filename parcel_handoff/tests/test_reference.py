import json
from pathlib import Path
import unittest
import numpy as np
from parcel_handoff.sim import Scene, actions, p
from parcel_handoff.rgb import track

CFG=json.loads((Path(__file__).parents[1]/'configs/smoke.json').read_text())

class ReferenceTests(unittest.TestCase):
    def test_ballistic_candidates(self):
        for action in actions():
            vx,_,vz=action['velocity']
            t=(vz+np.sqrt(vz*vz+2*9.81*.27))/9.81
            self.assertAlmostEqual(vx*t,float(action['id'].split('x')[1]))

    def test_flight_reset_and_rgb(self):
        scene=Scene(CFG,.4,.4,'launch')
        try:
            scene.reset([0,0,.3],[2,0,0]); first=scene.rgb()
            for _ in range(12): p.stepSimulation()
            state=scene.state(.05)
            self.assertFalse(state['contacts'])
            self.assertAlmostEqual(state['position'][0],.1,places=5)
            self.assertLess(abs(state['position'][2]-(.3-.5*9.81*.05**2)),.002)
            scene.reset([0,0,.3],[2,0,0])
            self.assertTrue(np.array_equal(first,scene.rgb()))
            measured=track(first,scene.span,scene.center)
            self.assertTrue(measured['valid'])
            self.assertLess(abs(measured['x']),.01)
            self.assertLess(abs(measured['z']-.3),.01)
        finally: scene.close()

    def test_resolved_camera_and_perturbed_reset(self):
        cfg=json.loads((Path(__file__).parents[1]/'configs/probe_resolution.json').read_text())
        scene=Scene(cfg,.75,.4,'slide')
        try:
            scene.reset([.023,.003,.0301],[.61,0,0],.02)
            state=scene.state(0)
            self.assertAlmostEqual(state['position'][1],.003)
            self.assertAlmostEqual(state['velocity'][0],.61)
            self.assertAlmostEqual(p.getEulerFromQuaternion(state['quaternion'])[2],.02)
            scene.reset([.023,0,.0301],[.6,0,0])
            measured=track(scene.rgb(),scene.span,scene.center)
            self.assertTrue(measured['valid'])
            self.assertLess(abs(measured['x']-.023),.001)
            self.assertLess(abs(measured['width']*scene.span/cfg['width']-.18),.002)
        finally:scene.close()

    def test_retention_and_miss(self):
        scene=Scene(CFG,.4,.4,'launch')
        try:
            for position,expected in (([.75,0,.0301],True),([0,0,.3],False)):
                scene.reset(position,[0,0,0]); states=[]
                for i in range(720):
                    p.stepSimulation()
                    if i>=660: states.append(scene.state((i+1)/240))
                self.assertEqual(all(s['settled'] for s in states),expected)
                if expected: self.assertIn('tray_floor',states[-1]['contacts'])
        finally: scene.close()

if __name__=='__main__': unittest.main()
