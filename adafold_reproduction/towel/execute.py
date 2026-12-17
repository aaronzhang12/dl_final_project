"""Run from the authors' FlingBot installation inside an Oscar GPU allocation."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyflex
import torch
from PIL import Image
from environment.flex_utils import get_current_covered_area, get_image, set_scene
from environment.Memory import Memory
from environment.simEnv import SimEnv
from environment.tasks import Task
from learning.nets import prepare_image
from utils import config_parser, setup_network

from protocol import (
    SPEED,
    SPEED_ORDER,
    fabrics,
    plan_digest_cached,
    select_speed,
    trials,
)


def digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def store_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def snapshot():
    return {
        "pos": pyflex.get_positions().copy(),
        "vel": pyflex.get_velocities().copy(),
        "shape": pyflex.get_shape_states().copy(),
        "phase": pyflex.get_phases().copy(),
    }


def geometry(cloth, pose):
    return Task(
        name="cloth{}-pose{}".format(cloth["id"], pose),
        flatten_area=0.0,
        initial_coverage=0.0,
        task_difficulty="partial-fold",
        cloth_size=[72, 96],
        cloth_stiff=cloth["stiffness"],
        cloth_mass=cloth["mass"],
        cloth_pos=[0, 1, 0],
    )


def new_scene(env, task):
    env.current_task = task
    set_scene(task.get_config())
    env.action_tool.reset([0.2, 0.5, 0.0])
    env.set_grasp(False)
    env.episode_memory = Memory()
    env.terminate = False


def make_start(env, cloth, pose, path):
    task = geometry(cloth, pose)
    new_scene(env, task)
    pos = pyflex.get_positions().reshape(-1, 4).copy()
    # Keep the inverse particle masses from this cloth's native scene.
    for axis in (0, 2):
        pos[:, axis] -= np.mean(pos[:, axis])
    pos[:, 1] = env.particle_radius
    flat = get_current_covered_area(env.particle_radius, pos.copy())
    axis = (2, 0)[pose]
    hinge = float(pos[:, axis].min() + np.ptp(pos[:, axis]) * (0.63, 0.69)[pose])
    flap = np.maximum(pos[:, axis] - hinge, 0)
    angle = np.deg2rad(165.0)
    pos[:, axis] += flap * (np.cos(angle) - 1)
    pos[:, 1] += flap * np.sin(angle) + 0.012
    pyflex.set_positions(pos.flatten())
    pyflex.set_velocities(np.zeros_like(pyflex.get_velocities()))
    env.reset_end_effectors()
    for _ in range(200):
        pyflex.step()
    state = snapshot()
    with path.with_suffix(".partial").open("wb") as out:
        np.savez(out, flat=flat, plan=plan_digest_cached, **state)
    path.with_suffix(".partial").replace(path)


def restore(env, task, state):
    new_scene(env, task)
    pyflex.set_positions(state["pos"])
    pyflex.set_velocities(state["vel"])
    pyflex.set_shape_states(state["shape"])
    pyflex.set_phases(state["phase"])
    env.action_tool.particle_inv_mass = state["pos"].reshape(-1, 4)[:, 3].copy()
    now = snapshot()
    for k in now:
        if not np.array_equal(now[k], state[k]):
            raise RuntimeError("Failed to restore " + k)
    return digest(*(now[k] for k in ("pos", "vel", "shape", "phase")))


class RecordingEnv(SimEnv):
    """Photograph selected simulator steps without toggling upstream's motion-changing video flag."""

    def step_simulation(self):
        super().step_simulation()
        if getattr(self, "recording", False):
            self.steps += 1
            self.ever_held = max(
                self.ever_held,
                sum(v is not None for v in self.action_tool.picked_particles),
            )
            if self.steps % 12 == 0:
                self.capture()

    def capture(self):
        self.frames.append(
            np.asarray(Image.fromarray(get_image()[0]).resize((256, 256))).copy()
        )
        self.frame_steps.append(self.steps)

    def stretch_cloth(self, grasp_dist, fling_height=0.3):
        self.initial_span = float(grasp_dist)
        if self.rule is None:
            return super().stretch_cloth(grasp_dist, fling_height)
        target = min(0.7, max(grasp_dist, grasp_dist * self.rule["span_ratio"]))
        self.movep(
            [[target / 2, fling_height, -0.3], [-target / 2, fling_height, -0.3]],
            speed=5e-4,
        )
        return target

    def lift_cloth(self, grasp_dist, fling_height=0.3):
        if self.rule is None:
            return super().lift_cloth(grasp_dist, fling_height)
        height = self.rule["height_m"]
        self.movep(
            [[grasp_dist / 2, height, -0.3], [-grasp_dist / 2, height, -0.3]],
            speed=1e-3,
        )
        return height

    def fling_primitive(self, dist, fling_height, fling_speed):
        self.swing = {
            "height_m": float(fling_height),
            "span_ratio": float(dist / self.initial_span),
        }
        return super().fling_primitive(dist, fling_height, fling_speed)


def request_grasps(env, policy):
    obs = env.get_obs()
    env.transformed_obs = prepare_image(
        obs, env.get_transformations(), env.obs_dim, parallelize=False
    )
    primitive, act = env.get_max_value_valid_action(
        policy.act([env.transformed_obs])[0]
    )
    if primitive is None:
        return None
    return {
        "p1": np.asarray(act["p1"]).tolist(),
        "p2": np.asarray(act["p2"]).tolist(),
        "p1_grasp_cloth": bool(act["p1_grasp_cloth"]),
        "p2_grasp_cloth": bool(act["p2_grasp_cloth"]),
    }


def run_trial(
    env,
    row,
    rule,
    grasp,
    start_hash,
    expected_image,
    output,
    checkpoint_hash,
    source_sha,
):
    env.rule = rule
    env.swing = None
    env.fling_speed = 0.006 * SPEED.get(row["method"], 1.0)
    env.ever_held = 0
    env.steps = 0
    env.frames = []
    env.frame_steps = []
    env.capture()
    start_image = digest(env.frames[0])
    if start_image != expected_image:
        raise RuntimeError("The camera image changed after restoring the saved towel")
    env.recording = True
    start_area = env.compute_coverage()
    if grasp is not None:
        args = dict(grasp)
        for i, k in enumerate(("p1", "p2")):
            args[k] = np.array(args[k], dtype=float)
            args[k][[0, 2]] += row["offset_m"][i]
        env.pick_and_fling_primitive(**args)
    env.set_grasp(False)
    env.reset_end_effectors()
    for _ in range(120):
        env.step_simulation()
    env.recording = False
    env.capture()
    final_area = env.compute_coverage()
    flat = env.current_task.flatten_area
    stamp = digest(
        np.frombuffer(
            json.dumps([grasp, row["offset_m"]], sort_keys=True).encode(),
            dtype=np.uint8,
        )
    )
    record = dict(
        row,
        coverage=100 * final_area / flat,
        initial_coverage=100 * start_area / flat,
        start_hash=start_hash,
        start_image_hash=start_image,
        grasp_hash=stamp,
        grasp=grasp,
        maximum_hands_holding=env.ever_held,
        swing=env.swing,
        plan=plan_digest_cached,
        flat_area_m2=flat,
        final_area_m2=final_area,
        steps=env.steps,
        checkpoint_sha256=checkpoint_hash,
        experiment_commit=source_sha,
        job=os.environ["SLURM_JOB_ID"],
    )
    frame_file = output / "frames" / (row["id"] + ".npz")
    with frame_file.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, rgb=np.stack(env.frames), step=np.array(env.frame_steps))
    frame_file.with_suffix(".partial").replace(frame_file)
    store_json(output / "measurements" / (row["id"] + ".json"), record)
    return record


def execute(args):
    from statistics import median

    source_sha = os.environ["TOWEL_EXPERIMENT_COMMIT"]
    h = hashlib.sha256()
    with args.weights.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    checkpoint_hash = h.hexdigest()
    root = args.output
    for sub in ("states", "grasps", "frames", "measurements", "attempts"):
        (root / sub).mkdir(exist_ok=True, parents=True)
    opts = config_parser().parse_args(
        ["--eval", "--load", str(args.weights), "--render_engine", "opengl"]
    )
    policy, _, _ = setup_network(opts)
    policy.eval()
    # The upstream evaluation helper zeroes a different attribute; a saved exploration
    # probability must never cause two methods to receive different random grasps.
    with torch.no_grad():
        policy.action_expl_prob.zero_()
        policy.value_expl_prob.zero_()
    env = RecordingEnv(
        replay_buffer_path=str(root / "reference.hdf5"), get_task_fn=None, **vars(opts)
    )
    schedule = list(trials())
    rule_path = root / "training-rule.json"
    cloths = fabrics()
    phases = {
        "smoke": [
            r
            for r in schedule
            if r["cloth"] == 0 and r["repeat"] == 0 and r["method"] == "published"
        ],
        "training": [r for r in schedule if r["split"] == "training"],
        "development": [r for r in schedule if r["split"] == "development"],
    }
    import random

    jobs = list(phases[args.stage])
    random.Random(24701203).shuffle(jobs)
    if args.stage == "training":
        jobs.sort(key=lambda row: row["method"] != "published")

    def freeze_training_choice():
        from statistics import mean

        rows = [
            json.loads((root / "measurements" / (r["id"] + ".json")).read_text())
            for r in phases["training"]
        ]
        if any(
            r["plan"] != plan_digest_cached
            or r["experiment_commit"] != source_sha
            or r["checkpoint_sha256"] != checkpoint_hash
            for r in rows
        ):
            raise RuntimeError("Training files have different experiment settings")
        scores = {
            m: mean(r["coverage"] for r in rows if r["method"] == m)
            for m in SPEED_ORDER
        }
        return {
            "method": select_speed(scores),
            "mean_training_coverage": scores,
            "geometry": json.loads(rule_path.read_text()),
            "plan": plan_digest_cached,
            "checkpoint": checkpoint_hash,
            "source": source_sha,
        }

    frozen_path = root / "single-motion-from-training.json"
    if (
        args.stage == "development"
        and json.loads(frozen_path.read_text()) != freeze_training_choice()
    ):
        raise RuntimeError("Training decision changed before development evaluation")
    rule = None
    for row in jobs:
        receipt = root / "measurements" / (row["id"] + ".json")
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            if (
                previous["plan"] != plan_digest_cached
                or previous["checkpoint_sha256"] != checkpoint_hash
                or previous["experiment_commit"] != source_sha
                or not (root / "frames" / (row["id"] + ".npz")).is_file()
            ):
                raise RuntimeError(
                    "Existing execution does not match this experiment: " + row["id"]
                )
            continue
        if row["method"] != "published" and rule is None:
            if args.stage == "training":
                records = [
                    json.loads(
                        (root / "measurements" / (r["id"] + ".json")).read_text()
                    )
                    for r in schedule
                    if r["split"] == "training" and r["method"] == "published"
                ]
                swings = [r["swing"] for r in records if r["swing"]]
                if not swings:
                    raise RuntimeError("No native training grasp reached the swing")
                rule = {
                    k: float(median(s[k] for s in swings))
                    for k in ("span_ratio", "height_m")
                }
                store_json(rule_path, rule)
            else:
                rule = json.loads(rule_path.read_text())
        case = "cloth{:02d}-pose{}".format(row["cloth"], row["pose"])
        state_path = root / "states" / (case + ".npz")
        cloth = cloths[row["cloth"]]
        if not state_path.exists():
            make_start(env, cloth, row["pose"], state_path)
        with np.load(str(state_path), allow_pickle=False) as state:
            if str(state["plan"]) != plan_digest_cached:
                raise RuntimeError("Start belongs to a different plan")
            task = geometry(cloth, row["pose"])
            task.flatten_area = float(state["flat"])
            start_hash = restore(env, task, state)
            grasp_file = root / "grasps" / (case + ".json")
            if not grasp_file.exists():
                start_image = digest(
                    np.asarray(Image.fromarray(get_image()[0]).resize((256, 256)))
                )
                grasp = request_grasps(env, policy)
                store_json(
                    grasp_file,
                    {
                        "start_hash": start_hash,
                        "start_image_hash": start_image,
                        "checkpoint": checkpoint_hash,
                        "grasp": grasp,
                    },
                )
            saved = json.loads(grasp_file.read_text())
            if (
                saved["start_hash"] != start_hash
                or saved["checkpoint"] != checkpoint_hash
            ):
                raise RuntimeError(
                    "Grasp was selected on a different starting state or checkpoint"
                )
            # Restore after policy observation as well, so inference cannot change the task.
            restore(env, task, state)
            attempt = root / "attempts" / (row["id"] + ".json")
            if attempt.exists():
                raise RuntimeError(
                    "A previous attempt started without a completed record: "
                    + row["id"]
                )
            store_json(
                attempt,
                dict(
                    row,
                    plan=plan_digest_cached,
                    source=source_sha,
                    job=os.environ["SLURM_JOB_ID"],
                ),
            )
            run_trial(
                env,
                row,
                rule if row["method"] != "published" else None,
                saved["grasp"],
                start_hash,
                saved["start_image_hash"],
                root,
                checkpoint_hash,
                source_sha,
            )
    if args.stage == "training":
        store_json(frozen_path, freeze_training_choice())
    if args.stage == "smoke":
        smoke = [
            json.loads((root / "measurements" / (r["id"] + ".json")).read_text())
            for r in jobs
        ]
        if any(
            r["maximum_hands_holding"] != 2
            or r["swing"] is None
            or not 0 < r["initial_coverage"] < 85
            for r in smoke
        ):
            raise RuntimeError(
                "Inspect the two training checks: a towel was already open or both grasps failed to hold it through preparation"
            )
    pyflex.clean()


if __name__ == "__main__":
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "training", "development"])
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the Oscar allocation")
    options.output.mkdir(exist_ok=True, parents=True)
    with (options.output / ".execute.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(options)
