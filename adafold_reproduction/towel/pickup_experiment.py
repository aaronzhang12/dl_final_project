"""Paired grasp and swing diagnostic on the two saved starts of training towel 0."""
import json
import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image
from environment.flex_utils import get_image, update_camera

from execute import (RecordingEnv, config_parser, fabrics, geometry, plan_digest_cached,
                     pyflex, restore, run_trial, store_json)

ORIGINAL = Path("/fling/output")
OUTPUT = Path("/fling/pickup-v1")
X = {"left": .2, "center": .5, "right": .8}
SPACING = {"narrow": .30, "wide": .70}
PICKUPS = ["published"] + [x+"-"+s for x in ("left", "center", "right")
                           for s in ("narrow", "wide")]
MOTION_PICKUPS = ("published", "left-wide", "right-wide")
MOTIONS = (("speed-075", .20), ("speed-100", .20), ("speed-075", .08), ("speed-100", .08))
FOCAL = 360 / math.tan(math.radians(39.5978 / 2))


def read(path):
    return json.loads(path.read_text())


def schedule():
    for m, (method, forward) in enumerate(MOTIONS):
        rows = []
        for pose in range(2):
            for repeat in range(4):
                rng = random.Random(100000 + 100 * pose + repeat)
                offsets = []
                for hand in range(2):
                    radius = .002 * math.sqrt(rng.random())
                    angle = 2 * math.pi * rng.random()
                    offsets.append([radius * math.cos(angle), radius * math.sin(angle)])
                for pickup in (PICKUPS if m == 0 else MOTION_PICKUPS):
                    identifier = "f{}-r{}-{}-m{}".format(pose+1, repeat+1, pickup, m)
                    rows.append(dict(id=identifier, cloth=0, split="training", pose=pose,
                                     repeat=repeat, pickup=pickup, method=method, motion=m,
                                     forward_m=forward, offset_m=offsets))
        random.Random(24701207+m).shuffle(rows)
        yield from rows


def custom_grasp(name, depth, mask):
    ys, xs = np.where(mask)
    location, spacing = name.split("-")
    col = int(round(xs.min()+np.ptp(xs)*X[location]))
    points = []
    # Hand 1 moves to positive world X after pickup, which is down in this view.
    for sign in (1, -1):
        row = int(round(ys.min()+np.ptp(ys)*(.5+sign*SPACING[spacing]/2)))
        if not mask[row, col]:
            raise ValueError("Target lies outside towel: "+name)
        d = float(depth[row, col])
        if not 1.8 < d < 2.05:
            raise ValueError("Invalid depth on towel")
        points.append([(row-359.5)*d/FOCAL, 2-d, -(col-359.5)*d/FOCAL])
    return dict(p1=points[0], p2=points[1], p1_grasp_cloth=True, p2_grasp_cloth=True)


class PickupEnv(RecordingEnv):
    in_swing = False

    def movep(self, pos, **kwargs):
        # Match the native initial lift target even when pickup separation changes.
        p = np.array(pos, dtype=float)
        if getattr(self, "recording", False):
            if kwargs.get("speed") == .005 and np.allclose(p[:, 1:], [[.3, -.3]]*2):
                p[:, 0] = [self.reference_span/2, -self.reference_span/2]
            if self.in_swing and np.allclose(p[:, 2], .2):
                p[:, 2] = self.forward
        return super().movep(p, **kwargs)

    def stretch_cloth(self, grasp_dist, fling_height=.3):
        self.initial_span = grasp_dist
        target = self.fixed_span
        self.movep([[target/2, fling_height, -.3], [-target/2, fling_height, -.3]], speed=.0005)
        return target

    def fling_primitive(self, dist, fling_height, fling_speed):
        self.capture()
        self.preswing = len(self.frames)-1
        self.holding = [v is not None for v in self.action_tool.picked_particles]
        camera = self.current_task.get_config()["camera_params"]
        try:
            update_camera({"default_camera": dict(pos=[0,.63,.97], angle=[0,-.23,0],
                                                   width=720,height=720)})
            Image.fromarray(get_image()[0]).resize((432,432)).save(str(self.side))
        finally:
            update_camera(camera)
        self.in_swing = True
        try:
            return super().fling_primitive(dist, fling_height, fling_speed)
        finally:
            self.in_swing = False


def main():
    sha = os.environ["TOWEL_EXPERIMENT_COMMIT"]
    job = os.environ["SLURM_JOB_ID"]
    OUTPUT.mkdir(exist_ok=False)
    for sub in ("measurements", "attempts", "frames", "views"):
        (OUTPUT/sub).mkdir()
    rows = list(schedule())
    assert len(rows) == len({r["id"] for r in rows}) == 128
    store_json(OUTPUT/"plan.json", dict(rows=rows,commit=sha,job=job,practical_points=5))
    opts = config_parser().parse_args(["--eval", "--load", "/fling/flingbot.pth",
                                       "--render_engine", "opengl"])
    env = PickupEnv(replay_buffer_path=str(OUTPUT/"reference.hdf5"),get_task_fn=None,**vars(opts))
    rule = read(ORIGINAL/"training-rule.json")
    for row in rows:
        identifier = row["id"]
        case = "cloth00-pose{}".format(row["pose"])
        saved = read(ORIGINAL/"grasps"/(case+".json"))
        native = saved["grasp"]
        with np.load(str(ORIGINAL/"states"/(case+".npz")), allow_pickle=False) as state:
            assert str(state["plan"]) == plan_digest_cached
            task = geometry(fabrics()[0],row["pose"])
            task.flatten_area = float(state["flat"])
            fingerprint = restore(env,task,state)
        assert fingerprint == saved["start_hash"]
        rgb, depth = get_image()
        mask = rgb[:,:,0].astype(float)-rgb[:,:,1] > 15
        grasp = native if row["pickup"] == "published" else custom_grasp(row["pickup"],depth,mask)
        actual = np.array([grasp[k] for k in ("p1","p2")])
        actual[:,[0,2]] += row["offset_m"]
        row["pixels_256"] = (127.5+(FOCAL*256/720)*actual[:,[2,0]]*[-1,1]/
                             (2-actual[:,1:2])).tolist()
        ref = np.array([native[k] for k in ("p1","p2")])[:,[0,2]] + row["offset_m"]
        env.reference_span = float(np.linalg.norm(ref[0]-ref[1]))
        env.fixed_span = min(.7, env.reference_span*rule["span_ratio"])
        row["fixed_span_m"] = env.fixed_span
        env.forward = row["forward_m"]
        env.holding = []
        env.preswing = None
        env.side = OUTPUT/"views"/(identifier+"-side.png")
        store_json(OUTPUT/"attempts"/(identifier+".json"),row)
        result = run_trial(env,row,rule,grasp,fingerprint,saved["start_image_hash"],OUTPUT,
                           saved["checkpoint"],sha)
        for key, ix in (("start",0),("before",env.preswing),("settled",-1)):
            if ix is not None:
                Image.fromarray(env.frames[ix]).save(str(OUTPUT/"views"/(identifier+"-"+key+".png")))
        result.update(hands_at_swing=env.holding, pre_swing_frame=env.preswing)
        store_json(OUTPUT/"measurements"/(identifier+".json"),result)
        print(identifier, round(result["coverage"],2), env.holding, flush=True)
    pyflex.clean()


if __name__ == "__main__":
    main()
