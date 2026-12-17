"""Generate the paper corpus, matched fine-tuning corpus and independent probe clips."""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
import numpy as np
from PIL import Image

from protocol import (UPSTREAM, DATA, PAPER, SOURCE, VALID, MATERIALS, PAPER_N, MIXED_N,
                      VALID_N, key, atomic_json, split_manifest)
import pilot
from Adafold.trajectory.trajectory import Action_Sampler_Simple

pilot.ASSETS = UPSTREAM / "assistive_gym/envs/assets"

def jobs():
    for setting in MATERIALS:
        yield "clip", setting, 0
    for i in range(max(PAPER_N, MIXED_N, VALID_N)):
        if i < PAPER_N:
            yield "paper", PAPER, i
        if i < MIXED_N:
            yield "mixed", SOURCE[i % len(SOURCE)], i
        if i < VALID_N:
            yield "valid", VALID[i % len(VALID)], i

def run(spec):
    group, setting, i = spec
    path = DATA / group / (key(setting) + ("" if group == "clip" else f"-{i:04d}") + ".npz")
    if path.is_file():
        return
    group_seed = {"paper": 10000, "mixed": 20000, "valid": 30000,
                  "clip": 40000, "smoke": 50000}[group]
    np.random.seed(group_seed + i)
    connection = pilot.pb.connect(pilot.pb.DIRECT)
    try:
        scene = pilot.Scene(*setting)
        if group == "clip":
            frames = pilot.probe(scene)
            assert frames.shape == (12, 224, 224, 3) and (frames[0] != frames[5]).any()
            payload = dict(frames=frames)
            if setting in (PAPER, SOURCE[0]):
                Image.fromarray(np.concatenate(frames[[0,5,11]], axis=1)).save(path.with_suffix(".png"))
        else:
            start, place = scene.initial[[0, 24]].copy()
            scene.grasp(0)
            scene.go(start + [0, 0, 0.01])
            start = scene.position.copy()
            place[2] = 0.01
            sampler = Action_Sampler_Simple(N=12, action_len=0.03, c_threshold=0,
                                            pp_dir=place-start, starting_point=start)
            path_points = sampler.sample_trajectory(starting_point=start, target_point=place)
            meshes = [scene.mesh()[scene.moving]]
            grips = [scene.position.copy()]
            for waypoint in path_points[1:]:
                scene.go(waypoint)
                meshes.append(scene.mesh()[scene.moving])
                grips.append(scene.position.copy())
            # Dynamics rollouts predict motion while grasped. Evaluate the actual settled fold.
            scene.release()
            mesh = np.asarray(meshes, dtype=np.float32)
            if not np.isfinite(mesh).all() or np.max(np.abs(mesh)) > 1:
                raise RuntimeError(f"Unstable cloth trajectory {spec}")
            payload = dict(mesh=mesh, grip=np.asarray(grips, dtype=np.float32),
                           material=np.array(setting), settled_iou=pilot.overlap(scene))
        with path.with_suffix(".partial").open("wb") as fh:
            np.savez_compressed(fh, **payload)
        path.with_suffix(".partial").replace(path)
    finally:
        pilot.pb.disconnect(connection)

def main():
    for group in ("clip", "paper", "mixed", "valid"):
        (DATA / group).mkdir(parents=True, exist_ok=True)
    atomic_json(DATA / "split.json", split_manifest())
    tasks = list(jobs())
    start = monotonic()
    with ProcessPoolExecutor(max_workers=int(os.environ["SLURM_CPUS_PER_TASK"]),
                             mp_context=mp.get_context("fork")) as pool:
        for n, _ in enumerate(pool.map(run, tasks), 1):
            if n % 20 == 0:
                print(f"{n}/{len(tasks)} items, {monotonic()-start:.1f}s", flush=True)
    atomic_json(DATA / "complete.json", dict(items=len(tasks), elapsed_seconds=monotonic()-start))

if __name__ == "__main__":
    main()
