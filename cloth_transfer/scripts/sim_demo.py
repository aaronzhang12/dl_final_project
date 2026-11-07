"""Standalone Python 3.6 entry point: run in the legacy simulation environment."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from cloth_transfer.analysis.viewers import write_replay
from cloth_transfer.control.trajectory import sample_trajectory
from cloth_transfer.sim.demo_config import validate_config


def verify_source():
    root = Path(os.environ.get("SOFTGYM_SOURCE_DIR", str(PROJECT / "external" / "softgym"))).resolve()
    lock = json.loads((PROJECT / "containers" / "softgym.lock.json").read_text())
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"]).decode().strip()
    changes = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"])
    if revision != lock["commit"] or changes.strip():
        raise RuntimeError("SoftGym must match the clean, pinned source checkout.")
    import softgym
    if Path(softgym.__file__).resolve().parent != root / "softgym":
        raise RuntimeError("Imported SoftGym differs from the pinned checkout.")
    import pyflex
    binary = Path(pyflex.__file__).resolve()
    if binary.parent != root / "PyFlex" / "bindings" / "build":
        raise RuntimeError("Imported PyFlex differs from the pinned checkout build.")
    lock["pyflex_binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs" / "sim_demo.json")
    parser.add_argument("--mode", choices=("settle", "lift", "fold"), default="lift")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--window", action="store_true", help="Native viewer; requires a working Linux display")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("Requires Linux x86_64/NVIDIA. Use cloth-transfer preview on this machine.")
    if args.window and not os.environ.get("DISPLAY"):
        parser.error("--window requires DISPLAY; omit it for headless PNG/browser replay.")
    settings = validate_config(json.loads(args.config.read_text()))
    lock = verify_source()
    import numpy as np
    from PIL import Image
    from cloth_transfer.sim.softgym_adapter import DemoClothEnv

    output = args.output or PROJECT / "runs" / ("sim-" + datetime.utcnow().strftime("%Y%m%dT%H%M%S%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    (output / "frames").mkdir()
    record = {"schema_version": 1, "purpose": settings["purpose"], "status": "running",
              "valid": False, "mode": args.mode, "settings": settings, "softgym_commit": lock["commit"],
              "python": sys.version, "platform": platform.platform(), "frames": [], "commands": [],
              "physics_timestep_seconds": lock["physics_timestep_seconds"],
              "pyflex_binary_sha256": lock["pyflex_binary_sha256"],
              "timings_seconds": {"step_and_observation": 0.0, "render_and_save": 0.0}}
    manifest = output / "manifest.json"
    manifest.write_text(json.dumps(record, indent=2))
    environment = None
    started = time.perf_counter()
    step_count = 0
    timestep = lock["physics_timestep_seconds"]
    np.random.seed(settings["seed"])
    try:
        hardware = subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (output / "nvidia-smi.txt").write_bytes(hardware.stdout)
        if hardware.returncode:
            raise RuntimeError("nvidia-smi failed; see nvidia-smi.txt.")
        setup_started = time.perf_counter()
        environment = DemoClothEnv(settings, headless=not args.window)
        record["timings_seconds"]["initialization"] = time.perf_counter() - setup_started
        reset_started = time.perf_counter()
        initial = environment.reset_canonical()
        first_state = environment.get_state()
        environment.step_targets(environment.picker_positions(), False)
        repeated = environment.reset_canonical()
        second_state = environment.get_state()
        reset_errors = {key: float(np.max(np.abs(first_state[key] - second_state[key])))
                        for key in ("particle_pos", "particle_vel", "shape_pos")}
        record["reset_max_abs_errors"] = reset_errors
        record["timings_seconds"]["reset_check"] = time.perf_counter() - reset_started
        if not all(np.isfinite(value) for value in reset_errors.values()) or max(reset_errors.values()) > 1e-6:
            raise RuntimeError("Canonical reset check failed; do not collect research data.")
        record["initial_state_sha256"] = hashlib.sha256(initial.tobytes()).hexdigest()
        np.savez_compressed(str(output / "initial_state.npz"), **{
            key: value for key, value in second_state.items() if isinstance(value, np.ndarray)})
        starts, ends = environment.prepare_corner_grasps()

        def capture(phase):
            render_started = time.perf_counter()
            frame_path = "frames/{:05d}.png".format(step_count)
            Image.fromarray(environment.get_image(settings["image_size"], settings["image_size"])).save(str(output / frame_path))
            record["frames"].append({"path": frame_path, "time": step_count * timestep, "phase": phase})
            record["timings_seconds"]["render_and_save"] += time.perf_counter() - render_started

        def execute(targets, grip, phase):
            nonlocal step_count
            step_started = time.perf_counter()
            action, reward, info = environment.step_targets(targets, grip)
            record["timings_seconds"]["step_and_observation"] += time.perf_counter() - step_started
            step_count += 1
            record["commands"].append({"step": step_count, "time": step_count * timestep,
                                       "targets": np.asarray(targets).tolist(), "grip": grip,
                                       "action": action.tolist(), "phase": phase})
            if step_count % settings["record_every"] == 0:
                capture(phase)

        capture("initial")
        if args.mode != "settle":
            execute(starts, True, "grasp")
            expected = [0, settings["cloth_size"][0] * (settings["cloth_size"][1] - 1)]
            record["grasped_particles"] = list(environment.action_tool.picked_particles)
            if record["grasped_particles"] != expected:
                raise RuntimeError("Expected corner grasps were not acquired.")
            motion = dict(settings["trajectory"])
            if args.mode == "lift":
                ends = starts.copy()
                ends[:, 1] += settings["lift_height"]
                motion.update(offset1=[0.0, 0.0, 0.0], offset2=[0.0, 0.0, 0.0])
            path = sample_trajectory(starts.tolist(), ends.tolist(), motion, timestep)
            for targets in path[1:]:
                execute(targets, True, args.mode)
            execute(environment.picker_positions(), False, "release")
            record["released"] = all(value is None for value in environment.action_tool.picked_particles)
            if not record["released"]:
                raise RuntimeError("Picker release failed.")
            for retract_step in range(20):
                targets = environment.picker_positions().copy()
                targets[:, 1] += 0.005
                execute(targets, False, "retract")
        for settle_step in range(settings["settle_steps"]):
            execute(environment.picker_positions(), False, "settle")
        if step_count % settings["record_every"]:
            capture("final")
        metrics = environment.quality_components(initial)
        if not all(np.isfinite(value) for value in metrics.values()):
            raise RuntimeError("Non-finite geometry metrics.")
        record["metrics"] = metrics
        np.savez_compressed(str(output / "geometry.npz"), initial=initial, final=environment.particles(),
                            moving_indices=environment.fold_group_a, stationary_indices=environment.fold_group_b)
        record.update(status="completed", valid=True)
    except Exception as error:
        record.update(status="failed", failure_reason=str(error))
        raise
    finally:
        record["step_count"] = step_count
        record["timings_seconds"]["total"] = time.perf_counter() - started
        manifest.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        if record["frames"]:
            write_replay(output / "index.html", record["frames"])
        print("Demo artifacts: {}".format(output))
        if environment is not None:
            environment.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
