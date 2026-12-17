"""Run one non-folding SoftGym probe; compatible with the legacy Python 3.6 environment."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from cloth_transfer.analysis.viewers import write_replay
from cloth_transfer.control.probes import observation_commands, sampled_steps
from cloth_transfer.sim.demo_config import validate_config
from sim_demo import verify_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, choices=("lift", "pull"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/sim_demo.json")
    parser.add_argument("--observation-seconds", type=float, choices=(1.8, 3.22), default=3.22)
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Real SoftGym probes require the Linux/NVIDIA environment.")
    settings = validate_config(json.loads(args.config.read_text()))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "frames").mkdir()
    (args.output / "debug_frames").mkdir()
    record = {"schema_version": 1, "purpose": "probe_feasibility_only", "probe": args.probe,
              "status": "running", "valid": False, "settings": settings,
              "frames": [], "diagnostic_frames": [], "debug_frames": [], "commands": [],
              "model_input_policy": "ordered_rgb_only_no_commands_or_metadata",
              "rendering": "cloth_only_model_view_and_separate_picker_debug_view",
              "physics_timestep_seconds": 0.01,
              "timings_seconds": {"physics_and_observation": 0.0, "render_and_save": 0.0}}
    manifest = args.output / "manifest.json"
    manifest.write_text(json.dumps(record, indent=2))
    started = time.perf_counter()
    environment = None
    geometry = []
    try:
        record["source"] = verify_source()
        import numpy as np
        from PIL import Image
        from cloth_transfer.sim.softgym_adapter import DemoClothEnv

        np.random.seed(settings["seed"])
        hardware = subprocess.check_output(["nvidia-smi"])
        (args.output / "nvidia-smi.txt").write_bytes(hardware)
        setup_started = time.perf_counter()
        environment = DemoClothEnv(settings, headless=True)
        record["timings_seconds"]["initialization"] = time.perf_counter() - setup_started
        initial = environment.reset_canonical()
        first = environment.get_state()
        environment.step_targets(environment.picker_positions(), False)
        environment.reset_canonical()
        second = environment.get_state()
        errors = {key: float(np.max(np.abs(first[key] - second[key])))
                  for key in ("particle_pos", "particle_vel", "shape_pos")}
        record["reset_max_abs_errors"] = errors
        if not all(np.isfinite(value) and value <= 1e-6 for value in errors.values()):
            raise RuntimeError("Saved-state reset did not reproduce the initial state.")
        record["initial_state_sha256"] = hashlib.sha256(initial.tobytes()).hexdigest()
        starts, expected = environment.prepare_probe_grasps(args.probe)
        commands = observation_commands(starts.tolist(), args.probe, args.observation_seconds)
        schedule = set(sampled_steps(len(commands)))
        diagnostic_schedule = set(sampled_steps(len(commands), round(len(commands) * 0.01 * 30) + 1))
        record["commands_sha256"] = hashlib.sha256(json.dumps(commands, sort_keys=True).encode("utf-8")).hexdigest()
        version = "probe-smoke-v3-1p8-rgb-only" if args.observation_seconds == 1.8 else "probe-smoke-v2-fixed-targets-rgb-only"
        record["protocol"] = {"version": version, "motion_seconds": 1.0,
                              "observation_seconds": args.observation_seconds,
                              "recovery_seconds": round(args.observation_seconds - 1.22, 2), "lift_height": 0.15, "pull_distance": 0.04,
                              "anchor": "left-edge midpoint picker held fixed" if args.probe == "pull" else None,
                              "expected_particles": expected, "frame_count": 32,
                              "diagnostic_frame_count": len(diagnostic_schedule)}

        def capture(step, phase):
            render_started = time.perf_counter()
            relative = "frames/{:05d}.png".format(step)
            before = environment.get_state()
            Image.fromarray(environment.cloth_image()).save(str(args.output / relative))
            frame = {"path": relative, "time": step * 0.01, "phase": phase}
            if step in schedule:
                record["frames"].append(frame)
                geometry.append(environment.particles().copy())
            if step in diagnostic_schedule:
                record["diagnostic_frames"].append(frame)
                debug_path = "debug_frames/{:05d}.png".format(step)
                Image.fromarray(environment.get_image(settings["image_size"], settings["image_size"])).save(str(args.output / debug_path))
                record["debug_frames"].append(dict(frame, path=debug_path))
            after = environment.get_state()
            if not all(np.array_equal(before[key], after[key]) for key in ("particle_pos", "particle_vel", "shape_pos")):
                raise RuntimeError("Rendering changed simulator state.")
            record["timings_seconds"]["render_and_save"] += time.perf_counter() - render_started

        capture(0, "initial")
        for step, command in enumerate(commands, 1):
            step_started = time.perf_counter()
            action, reward, info = environment.step_targets(command["targets"], command["grip"])
            record["timings_seconds"]["physics_and_observation"] += time.perf_counter() - step_started
            record["commands"].append(dict(command, step=step, time=step * 0.01, action=action.tolist()))
            if command["phase"] == "grasp":
                record["grasped_particles"] = [int(p) if p is not None else None
                                               for p in environment.action_tool.picked_particles]
                if record["grasped_particles"] != expected:
                    raise RuntimeError("Probe failed to acquire the intended particles.")
            if command["phase"] == "release":
                record["released"] = all(value is None for value in environment.action_tool.picked_particles)
                if not record["released"]:
                    raise RuntimeError("Probe release failed.")
            if not np.isfinite(environment.particles()).all():
                raise RuntimeError("Non-finite particle geometry during probe.")
            if step in schedule or step in diagnostic_schedule:
                capture(step, command["phase"])
        geometry_array = np.stack(geometry)
        displacement = np.linalg.norm(geometry_array - initial[None, :, :], axis=2)
        record["diagnostics"] = {"maximum_particle_displacement": float(displacement.max()),
                                 "final_mean_displacement": float(displacement[-1].mean()),
                                 "maximum_height": float(geometry_array[:, :, 1].max())}
        np.savez_compressed(str(args.output / "privileged_geometry.npz"), initial=initial, sampled=geometry_array)
        if len(record["frames"]) != 32:
            raise RuntimeError("Probe frame count differs from protocol.")
        write_replay(args.output / "index.html", record["frames"])
        write_replay(args.output / "diagnostic.html", record["diagnostic_frames"])
        write_replay(args.output / "debug.html", record["debug_frames"])
        (args.output / "model_frames.json").write_text(json.dumps(
            {"rgb_frames": [frame["path"] for frame in record["frames"]]}, indent=2) + "\n", encoding="utf-8")
        record["render_state_checks_passed"] = True
        record.update(status="completed", valid=True, step_count=len(commands))
    except Exception as error:
        record.update(status="failed", failure_reason=str(error))
        raise
    finally:
        record["timings_seconds"]["total"] = time.perf_counter() - started
        manifest.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print("Probe artifacts: {}".format(args.output))
        if environment is not None:
            environment.close()


if __name__ == "__main__":
    main()
