"""One isolated exploratory SoftGym episode; Python 3.6 compatible."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sim_demo import verify_source
from cloth_transfer.analysis.viewers import write_replay
from cloth_transfer.control.trajectory import sample_trajectory
from cloth_transfer.control.task_screen import settings_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    case = json.loads(args.config.read_text())
    settings = settings_for(json.loads((ROOT / "configs/probe_visual.json").read_text()), case)
    lock = verify_source()
    import numpy as np
    import pyflex
    from PIL import Image
    from cloth_transfer.sim.softgym_adapter import DemoClothEnv
    from cloth_transfer.sim.task_metrics import measure_task

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "frames").mkdir()
    record = {"task_config": case, "settings": settings, "softgym_commit": lock["commit"],
              "pyflex_binary_sha256": lock["pyflex_binary_sha256"], "valid": False,
              "frames": [], "commands": [], "setup": {}, "metric_trace": []}
    environment = None
    step = 0
    started = time.perf_counter()
    np.random.seed(case["repeat"])
    try:
        environment = DemoClothEnv(settings)
        canonical = environment.reset_canonical().copy()
        dimx, dimz = settings["cloth_size"]
        corners = [0, dimx - 1, dimx * (dimz - 1), dimx * dimz - 1]
        moving = [corners[0], corners[2]]
        stationary = [corners[1], corners[3]]
        task = case["task"]

        def capture(phase):
            frame = "frames/{:05d}.png".format(step)
            Image.fromarray(environment.get_image(480, 480)).save(str(args.output / frame))
            record["frames"].append({"path": frame, "time": round(step * 0.01, 6), "phase": phase})

        def execute(targets, grip, phase):
            nonlocal step
            action, reward, info = environment.step_targets(targets, grip)
            if not np.isfinite(environment.particles()).all():
                raise ValueError("Non-finite simulated state")
            step += 1
            record["commands"].append({"step": step, "targets": np.asarray(targets).tolist(),
                                       "grip": bool(grip), "phase": phase})
            if step % 5 == 0:
                capture(phase)

        def move(ends, duration, arc=0.0, forward=0.0, phase="motion", grip=True, axis=0):
            offset = [0.0, arc, 0.0]
            offset[axis] = forward
            motion = {"duration": duration, "offset1": offset, "offset2": offset, "timing_bias": 0.0}
            path = sample_trajectory(environment.picker_positions().tolist(), np.asarray(ends).tolist(), motion)
            for targets in path[1:]:
                execute(targets, grip, phase)

        def acquire(indices, phase):
            positions = environment.particles()[indices].copy()
            positions[:, 1] += 0.02
            if step == 0:
                environment.action_tool.set_picker_pos(positions)
            else:
                above = environment.picker_positions().copy()
                above[:, 1] = 0.4
                move(above, 1.0, phase="regrasp_retract", grip=False)
                approach = positions.copy()
                approach[:, 1] = 0.4
                move(approach, 1.0, phase="regrasp_transit", grip=False)
                move(positions, 1.0, phase="regrasp_approach", grip=False)
            execute(positions, True, phase)
            picked = list(environment.action_tool.picked_particles)
            record.setdefault("grasps", []).append({"expected": indices, "actual": picked, "phase": phase})
            if any(index is None for index in picked):
                raise ValueError("Failed grasp: " + str(picked))
            if picked != indices:
                record.setdefault("warnings", []).append("Nearest particle differs from intended corner: {} vs {}".format(picked, indices))
                if task != "second_fold":
                    raise ValueError("Unexpected grasp outside the layered-cloth prototype")
            return positions

        def release_and_wait(phase, seconds):
            execute(environment.picker_positions(), False, phase)
            for index in range(int(round(seconds / 0.01))):
                target = environment.picker_positions().copy()
                if index < 20:
                    target[:, 1] += 0.005
                execute(target, False, "settle")

        if task in ("disturbed_fold", "spread"):
            state = pyflex.get_positions().reshape(-1, 4)
            normalized = (canonical[:, 0] - canonical[:, 0].min()) / np.ptp(canonical[:, 0])
            amplitude = case["disturbance"] if task == "disturbed_fold" else 0.06
            compression = 0.85 if task == "disturbed_fold" else 0.55
            state[:, 0] *= compression
            state[:, 1] += amplitude * np.sin(np.pi * normalized) ** 2
            pyflex.set_positions(state.flatten())
            pyflex.set_velocities(np.zeros((len(state), 3), dtype=np.float32).flatten())
            for index in range(100):
                pyflex.step()
            record["setup"].update(initialization="compressed sinusoidal mesh, then 1s free settling",
                                    x_compression=compression, wrinkle_height=amplitude,
                                    caveat="Same construction across materials; settled geometry can differ.")
        initial = environment.particles().copy()
        capture("initial")
        if task == "spread":
            moving = [dimx * (dimz // 2), dimx * (dimz // 2) + dimx - 1]
        acquire(moving, "initial_grasp")

        if task.startswith("hanging_"):
            target = environment.picker_positions().copy()
            target[:, 1] = case["hang_height"]
            if task == "hanging_laydown":
                target[:, 0] = canonical[stationary, 0]
            move(target, 2.0, phase="setup_lift")
            for index in range(100):
                execute(environment.picker_positions(), True, "setup_hang")
            record["setup"].update(initialization="lift edge for 2s, hold hanging for 1s",
                                    hang_height=case["hang_height"], held_particles=moving,
                                    caveat="Custom hanging task on pinned ClothFold scene, not native ClothDrop reset.")
        if task == "second_fold":
            target = canonical[stationary].copy()
            target[:, 1] += 0.02
            move(target, 2.0, 0.18, phase="setup_first_fold")
            release_and_wait("setup_first_release", 1.0)
            moving = [dimx // 2, dimx - 1]
            stationary = [dimx * (dimz - 1) + dimx // 2, dimx * dimz - 1]
            acquire(moving, "second_grasp")
            record["setup"].update(initialization="physical first half-fold then corner regrasp",
                                    caveat="Point pickers grasp one particle each, NOT both layers. First-fold state depends on material.")
        task_initial = environment.particles().copy()
        record["task_start_time"] = step * 0.01
        capture("task_start")
        ends = canonical[stationary].copy()
        if task == "hanging_laydown":
            ends = canonical[moving].copy()
        if task == "spread":
            ends = canonical[moving].copy()
        ends[:, 1] += 0.02 + case["release_height"]
        record["setup"].update(held_particles=moving, target_picker_positions=ends.tolist(),
                                canonical_width=float(np.ptp(canonical[:, 0])),
                                camera_position=settings["camera_position"], dt_seconds=0.01,
                                setup_seconds=step * 0.01)
        move(ends, case["duration"], case["arc"], case["forward"],
             axis=2 if task == "second_fold" else 0)
        execute(environment.picker_positions(), False, "release")
        record["released"] = all(value is None for value in environment.action_tool.picked_particles)
        record["release_time"] = step * 0.01
        for index in range(int(round(case["settle_seconds"] / 0.01))):
            target = environment.picker_positions().copy()
            if index < 20:
                target[:, 1] += 0.005
            execute(target, False, "settle")
            if index % 5 == 4:
                metrics = measure_task(task, canonical, environment.particles(), dimx, dimz)
                velocities = pyflex.get_velocities().reshape(-1, 3)
                record["metric_trace"].append(dict(metrics, time=step * 0.01,
                                                    rms_speed=float(np.sqrt(np.mean(velocities ** 2)))))
        capture("final")
        record["metrics"] = measure_task(task, canonical, environment.particles(), dimx, dimz)
        record["metrics"]["motion_seconds"] = case["duration"]
        record["metrics"]["task_seconds"] = step * 0.01 - record["task_start_time"]
        record["metrics"]["final_rms_speed"] = record["metric_trace"][-1]["rms_speed"]
        np.savez_compressed(str(args.output / "geometry.npz"), canonical=canonical,
                            initial=initial, task_initial=task_initial, final=environment.particles())
        if not all(np.isfinite(value) for value in record["metrics"].values()):
            raise ValueError("Non-finite metrics")
        record.update(valid=record["released"], status="completed")
    except Exception as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        (args.output / "manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        if record["frames"]:
            write_replay(args.output / "index.html", record["frames"])
        if environment is not None:
            environment.close()


if __name__ == "__main__":
    main()
