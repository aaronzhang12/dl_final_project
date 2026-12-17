"""Run one throw-to-target calibration episode inside the legacy SoftGym environment."""
import argparse
import json
import math
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from cloth_transfer.analysis.viewers import write_replay
from cloth_transfer.control.trajectory import timing_fraction
from cloth_transfer.sim.demo_config import validate_config
from sim_demo import verify_source


DT = 0.01
RUN_UP = 0.12
HEIGHT = 0.42
TARGET_X = 0.12


def launch_offsets(speed):
    """Accelerate over a fixed run-up. End at x=0 for both moving releases."""
    if speed <= 0:
        raise ValueError("Launch speed must be positive")
    steps = round(2 * RUN_UP / (speed * DT))
    return [-RUN_UP * (1 - (i / steps) ** 2) for i in range(1, steps + 1)]


class DropSettleTimeout(RuntimeError):
    """The control never reached a sustained stationary state."""


def hold_until_stationary(step_and_measure, record):
    speed_limit = 0.02
    required_steps = 50
    max_steps = 800
    diagnostics = dict(speed_limit=speed_limit, required_steps=required_steps,
                       max_steps=max_steps, rms_samples=[])
    record["drop_hold"] = diagnostics
    streak = 0
    for step in range(1, max_steps + 1):
        speed = step_and_measure()
        if not math.isfinite(speed):
            raise RuntimeError("Nonfinite particle velocity during drop hold")
        streak = streak + 1 if speed <= speed_limit else 0
        diagnostics.update(steps=step, last_rms=speed, consecutive_quiet_steps=streak)
        if step == 1 or step % 25 == 0 or streak == required_steps:
            diagnostics["rms_samples"].append([step, speed])
        if streak == required_steps:
            return
    raise DropSettleTimeout("Stationary control timed out after {:.2f}s; final RMS {:.5f}, "
                            "limit {:.5f}".format(max_steps * DT, speed, speed_limit))


def particle_rms_speed(env):
    import numpy as np
    velocities = np.asarray(env.get_state()["particle_vel"]).reshape(-1, 3)
    return float(np.sqrt(np.mean(np.sum(velocities ** 2, axis=1))))


def run(env, settings, action, root, record):
    import numpy as np
    from PIL import Image

    flat = env.reset_canonical()
    width = float(np.ptp(flat[:, 0]))
    floor = float(np.median(flat[:, 1]))
    target = flat.copy()
    target[:, 0] += TARGET_X - flat[:, 0].mean()
    target[:, 2] -= flat[:, 2].mean()
    starts, _ = env.prepare_corner_grasps()
    step = 0
    frames = []
    frame_dir = root / "frames"
    frame_dir.mkdir()

    def advance(points, grip, phase):
        nonlocal step
        env.step_targets(points, grip)
        step += 1
        if not np.isfinite(env.particles()).all():
            raise RuntimeError("Nonfinite particle position during " + phase)
        if step % 5 == 0 or phase == "release":
            path = "frames/{:05d}.png".format(step)
            Image.fromarray(env.get_image(settings["image_size"], settings["image_size"])).save(str(root / path))
            frames.append(dict(path=path, time=step * DT, phase=phase))

    advance(starts, True, "grasp")
    nx, nz = settings["cloth_size"]
    if list(env.action_tool.picked_particles) != [0, nx * (nz - 1)]:
        raise RuntimeError("Failed intended corner grasps")
    release = starts.copy()
    offset_x = record.get("initial_x_offset", 0.)
    release[:, 0] = offset_x
    release[:, 1] = HEIGHT
    start = release.copy()
    start[:, 0] = offset_x - RUN_UP
    for i in range(1, 101):
        advance(starts + (start - starts) * (i / 100), True, "lift")
    for _ in range(100):
        advance(start, True, "hang")

    if action == "drop":
        # Bring the pickers gently to rest at the same launch point as the throws.
        for i in range(1, 201):
            advance(start + (release - start) * timing_fraction(i / 200, 0), True, "approach")
        before = env.picker_positions().copy()

        def hold_step():
            nonlocal before
            before = env.picker_positions().copy()
            advance(release, True, "hold")
            return particle_rms_speed(env)

        hold_until_stationary(hold_step, record)
    else:
        for x in launch_offsets(record["nominal_speed"]):
            points = release.copy()
            points[:, 0] = offset_x + x
            before = env.picker_positions().copy()
            advance(points, True, "swing")

    velocity = (env.picker_positions() - before) / DT
    launch = env.particles().copy()
    if not np.allclose(env.picker_positions(), release, atol=1e-4):
        raise RuntimeError("Picker missed its release point")
    release_rms_speed = particle_rms_speed(env)
    record["release_cloth_rms_speed"] = release_rms_speed
    # A gap above the resting particle plane for *all* particles is required.
    clearance = floor + 0.005
    if launch[:, 1].min() <= clearance:
        raise RuntimeError("Cloth already touches the floor at release")

    trace = []
    for i in range(201):
        advance(release, False, "release" if i == 0 else "landing")
        if i == 0 and any(p is not None for p in env.action_tool.picked_particles):
            raise RuntimeError("Failed picker release")
        pos = env.particles()
        trace.append([float(pos[:, 0].mean()), float(pos[:, 1].min())])
    final = env.particles().copy()
    contact = next((i for i, row in enumerate(trace) if row[1] <= clearance), None)
    if contact is None:
        raise RuntimeError("No landing detected")
    rms_speed = particle_rms_speed(env)
    error = float(np.linalg.norm(final.mean(axis=0)[[0, 2]] - target.mean(axis=0)[[0, 2]]))
    record.update(release_picker_vx=velocity[:, 0].tolist(), target_center_x=TARGET_X,
                  release_cloth_center_x=float(launch[:, 0].mean()),
                  time_to_floor_threshold_s=(contact + 1) * DT,
                  forward_travel_to_floor_threshold=float(trace[contact][0] - launch[:, 0].mean()),
                  final_center_x=float(final[:, 0].mean()), center_error_widths=error / width,
                  particle_error_widths=float(np.linalg.norm(final - target, axis=1).mean()) / width,
                  final_rms_speed=rms_speed, settled=rms_speed <= 0.02)
    np.savez_compressed(str(root / "geometry.npz"), launch=launch, final=final, target=target,
                        post_release_center_x_and_min_y=trace)
    write_replay(root / "index.html", frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", required=True)
    parser.add_argument("--material", required=True)
    parser.add_argument("--plan", type=Path, help="Study plan; omitted for the original pilot")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads((PROJECT / "configs/probe_visual.json").read_text())
    from cloth_transfer.data.throws import STIFFNESS, check_plan, make_plan
    plan = json.loads(args.plan.read_text()) if args.plan else make_plan(True)
    check_plan(plan)
    if (args.action not in plan["actions"] or args.material not in plan["materials"]
            or not 0 <= args.start < len(plan["initial_x_offsets"])):
        parser.error("Unknown material, action or start for this plan.")
    settings.update(zip(STIFFNESS, plan["materials"][args.material]["stiffness"]))
    settings["camera_position"] = [0, 0.8, 0.65]
    validate_config(settings)
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(protocol="throw-v2-settled-drop", status="running", action=args.action, material=args.material, settings=settings,
                  nominal_speed=plan["actions"][args.action],
                  initial_x_offset=plan["initial_x_offsets"][args.start], timestep=DT, release_height=HEIGHT, run_up=RUN_UP)
    manifest = args.output / "manifest.json"
    manifest.write_text(json.dumps(record, indent=2))
    env = None
    try:
        record["source"] = verify_source()
        import numpy as np
        from cloth_transfer.sim.softgym_adapter import DemoClothEnv
        np.random.seed(settings["seed"])
        env = DemoClothEnv(settings, headless=True)
        run(env, settings, args.action, args.output, record)
        record["status"] = "completed"
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        manifest.write_text(json.dumps(record, indent=2, allow_nan=False))
        if env is not None:
            env.close()
    print("{} {}: center error {:.3f} widths, airborne travel {:.3f}, settled={}".format(
        args.material, args.action, record["center_error_widths"],
        record["forward_travel_to_floor_threshold"], record["settled"]), flush=True)


if __name__ == "__main__":
    try:
        main()
    except DropSettleTimeout as error:
        print(str(error), file=sys.stderr, flush=True)
        sys.exit(3)
