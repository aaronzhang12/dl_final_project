"""CPU development screen. Distances in metres, time in seconds."""

import argparse
from pathlib import Path
import numpy as np
import pybullet as p

OUT = Path(__file__).resolve().parent
DT = 1 / 240
VIEW = p.computeViewMatrix([0, -0.19, 0.55], [0, 0, 0.025], [0, 1, 0])
PROJ = p.computeProjectionMatrixFOV(36, 1, 0.01, 2)


def body(kind, dims, mass, pos, color, offset=0):
    collision = p.createCollisionShape(kind, **dims)
    visual_dims = dict(dims)
    if "height" in visual_dims:
        visual_dims["length"] = visual_dims.pop("height")
    visual = p.createVisualShape(kind, rgbaColor=color, **visual_dims)
    return p.createMultiBody(
        mass, collision, visual, pos, baseInertialFramePosition=[0, offset, 0]
    )


def camera_rgb():
    rgb = p.getCameraImage(
        64, 64, VIEW, PROJ, renderer=p.ER_TINY_RENDERER,
        flags=p.ER_NO_SEGMENTATION_MASK,
    )[2]
    return np.asarray(rgb, dtype=np.uint8).reshape(64, 64, 4)[:, :, :3].copy()


def reset_scene(obj, seed, rate, tray_friction=1.0):
    """Build and settle the original scene for a reproducible tabletop interaction."""
    dt = 1 / rate
    kind, x, y, h, shift, friction = obj[:6]
    rng = np.random.default_rng(seed)
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(dt)
    p.setPhysicsEngineParameter(numSolverIterations=40)
    tray = body(
        p.GEOM_BOX,
        dict(halfExtents=[1.0, 0.70, 0.01] if len(obj) > 6 else [0.23, 0.17, 0.01]),
        0,
        [0, 0, -0.01],
        [0.7, 0.7, 0.7, 1],
    )
    pos = [rng.uniform(-0.002, 0.002), rng.uniform(-0.002, 0.002), h + 0.0001]
    footprint = None
    if kind < 3:
        shape, dims = [
            (p.GEOM_BOX, dict(halfExtents=[x, y, h])),
            (p.GEOM_CYLINDER, dict(radius=y, height=2 * h)),
            (p.GEOM_SPHERE, dict(radius=h)),
        ][int(kind)]
    else:
        # Convex triangular or chamfered asymmetric parcel, in centroid coordinates.
        footprint = np.array(
            [[-x, -y], [x, -y], [0, y]]
            if kind == 3
            else [[-x, -y], [0.5 * x, -y], [x, -0.5 * y], [x, y], [-x, 0.6 * y]]
        )
        footprint -= footprint.mean(0)
        count = len(footprint)
        vertices = [[a, b, z] for z in (-h, h) for a, b in footprint]
        faces = []
        for i in range(1, count - 1):
            faces.extend([0, i + 1, i, count, count + i, count + i + 1])
        for i in range(count):
            j = (i + 1) % count
            faces.extend([i, j, j + count, i, j + count, i + count])
        shape, dims = p.GEOM_MESH, dict(vertices=vertices)

    if kind < 3:
        target = body(shape, dims, 0.25, pos, [0.16, 0.34, 0.79, 1], shift)
    else:
        collision = p.createCollisionShape(shape, **dims)
        visual = p.createVisualShape(
            shape, vertices=vertices, indices=faces, rgbaColor=[0.16, 0.34, 0.79, 1]
        )
        target = p.createMultiBody(
            0.25, collision, visual, pos, baseInertialFramePosition=[0, shift, 0]
        )
    p.changeDynamics(
        target,
        -1,
        lateralFriction=friction,
        rollingFriction=0.0003,
        linearDamping=0.002,
        angularDamping=0.002,
    )
    if len(obj) > 6:
        stiffness, damping = obj[6:8]
        p.changeDynamics(target, -1, contactStiffness=stiffness, contactDamping=damping)
    if len(obj) > 8:
        mass, rolling, restitution = obj[8:11]
        inertia = np.asarray(p.getDynamicsInfo(target, -1)[2]) * mass / 0.25
        p.changeDynamics(
            target,
            -1,
            mass=mass,
            localInertiaDiagonal=inertia,
            rollingFriction=rolling,
            restitution=restitution,
        )
        p.changeDynamics(tray, -1, restitution=0.35)
    p.changeDynamics(tray, -1, lateralFriction=tray_friction)
    yaw = rng.uniform(-0.09, 0.09)
    com, _ = p.getBasePositionAndOrientation(target)
    p.resetBasePositionAndOrientation(
        target, com, p.getQuaternionFromEuler([0, 0, yaw])
    )
    for _ in range(round(0.125 * rate)):
        p.stepSimulation()

    def center():
        com, ori = p.getBasePositionAndOrientation(target)
        return np.array(p.multiplyTransforms(com, ori, [0, -shift, 0], [0, 0, 0, 1])[0])

    return rng, target, tray, pos, yaw, footprint, center


def run(
    obj,
    seed,
    task,
    action,
    rate=240,
    capture=False,
    lookahead=0.0,
    stop_x=None,
    capture_origin=False,
    *,
    tray_friction=1.0,
    fingertip_friction=None,
):
    dt = 1 / rate
    kind, x, y, h = obj[:4]
    rng, target, tray, pos, yaw, footprint, center = reset_scene(
        obj, seed, rate, tray_friction
    )
    if task == "initial_view":
        return camera_rgb()

    start = center()
    push = task in ("push", "nudge", "feedback", "brake", "parking", "coast", "explore")
    probe = task in ("pulse", "nudge", "explore")
    duration = 0.3 if probe else (0.45 if push else action)
    length = (0.045 if probe else (0.12 if push else 0.30)) * rng.uniform(0.98, 1.02)
    if task == "explore":
        action, stroke, duration = action
        length *= stroke / 0.045
    if task in ("parking", "coast"):
        action, stroke, duration = action
        length *= stroke / 0.12
    if push:
        # Sphere fingertip starts outside every silhouette, at the target mid-height.
        offset = (
            (0.012 if task == "nudge" else action)
            + pos[1]
            + rng.uniform(-0.0015, 0.0015)
        )
        origin = np.array(
            [
                pos[0]
                - (
                    x
                    if kind == 0
                    else (
                        y if kind == 1 else (h if kind == 2 else -footprint[:, 0].min())
                    )
                )
                - 0.011,
                offset,
                h,
            ]
        )
        mover = body(p.GEOM_SPHERE, dict(radius=0.010), 0, origin, [0.85, 0.35, 0.1, 1])
        if fingertip_friction is not None:
            p.changeDynamics(mover, -1, lateralFriction=fingertip_friction)
    else:
        mover, origin = tray, np.array([0, 0, -0.01])
    frames = []
    max_slip = 0.0

    steps = round(
        (duration + (0.30 if probe else 1.20 if task == "coast" else 0.45)) / dt
    )
    sample = set(np.linspace(0, steps - 1, 12).astype(int))
    stopped_at = None
    for i in range(steps):
        if (probe or capture) and i in sample:
            frames.append(camera_rgb())

        def displacement(t):
            u = min(1, t / duration)
            if task == "coast":
                return length * u * u
            return length * (1 - np.cos(np.pi * u)) / 2

        d, e = displacement(i * dt), displacement((i + 1) * dt)
        if task == "brake" or stop_x is not None:
            if stopped_at is None and i % round(rate / 30) == 0:
                if center()[0] - start[0] + lookahead * p.getBaseVelocity(target)[0][
                    0
                ] >= (0.105 if stop_x is None else stop_x):
                    stopped_at = d
            if stopped_at is not None:
                d = e = stopped_at
        if task == "coast" and i == round(duration * rate):
            p.removeBody(mover)
        if task == "coast" and i >= round(duration * rate):
            p.stepSimulation()
            continue
        if task == "feedback":
            if i % max(1, round(rate / 30)) == 0:
                point = np.array(p.getBasePositionAndOrientation(mover)[0])
                objxy = center()[:2]
                error = start[:2] + [0.105, 0] - objxy
                heading = error / max(0.0001, np.linalg.norm(error))
                # Approach a point behind the object's center; allow lateral corrections.
                desired = objxy - heading * (min(x, y, h) * 0.48)
                velocity = (desired - point[:2]) * 36
                velocity *= min(1, 0.42 / max(0.0001, np.linalg.norm(velocity)))
                if np.linalg.norm(error) < 0.003 or i * dt >= duration:
                    velocity = np.zeros(2)
            p.resetBaseVelocity(mover, [*velocity, 0])
        else:
            p.resetBasePositionAndOrientation(mover, origin + [d, 0, 0], [0, 0, 0, 1])
            p.resetBaseVelocity(mover, [(e - d) / dt, 0, 0])
        p.stepSimulation()
        if task == "tray":
            max_slip = max(max_slip, np.linalg.norm((center() - start - [e, 0, 0])[:2]))
    if capture:
        return (frames, start, yaw) if capture_origin else frames
    delta = center() - start
    if task in ("coast", "parking"):
        return [
            *delta[:2],
            p.getEulerFromQuaternion(p.getBasePositionAndOrientation(target)[1])[2]
            - yaw,
        ]
    if task == "tray":
        # Record maximum planar slip and travel duration separately.
        return [max_slip, duration]
    if push and not probe:
        return [np.linalg.norm(delta[:2] - [0.105, 0]), delta[0], delta[1]]
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--novel-shapes", action="store_true")
    parser.add_argument("--group-start", type=int, default=0)
    parser.add_argument("--output", default="runs.npz")
    args = parser.parse_args()
    p.connect(p.DIRECT)
    objects = []
    clips = []
    trays = []
    pushes = []
    for j in range(args.count):
        # Four matched variants per silhouette, shared dimensions; independent groups for evaluation.
        group = args.group_start + j // 4
        rng = np.random.default_rng(5000 + group)
        kind = 3 + group % 2 if args.novel_shapes else group % 3
        x, y, h = rng.uniform([0.025, 0.025, 0.022], [0.044, 0.04, 0.049])
        shift = (-1 if j % 2 else 1) * rng.uniform(0.25, 0.48) * min(y, h)
        friction = (0.16 if j % 4 < 2 else 0.65) * rng.uniform(0.86, 1.14)
        obj = (kind, x, y, h, shift, friction)
        objects.append(obj)
        clips.append(
            [
                [run(obj, seed, task, 0) for task in ("nudge", "pulse")]
                for seed in (
                    100 * (args.group_start * 4 + j) + 21,
                    100 * (args.group_start * 4 + j) + 42,
                )
            ]
        )
        trays.append(
            [
                [
                    run(obj, seed, "tray", a)
                    for a in (0.30, 0.42, 0.55, 0.70, 0.90, 1.15)
                ]
                for seed in (
                    100 * (args.group_start * 4 + j) + 73,
                    100 * (args.group_start * 4 + j) + 85,
                )
            ]
        )
        pushes.append(
            [
                [
                    run(obj, seed, "push", a)
                    for a in (-0.024, -0.016, -0.008, 0, 0.008, 0.016, 0.024)
                ]
                for seed in (
                    100 * (args.group_start * 4 + j) + 73,
                    100 * (args.group_start * 4 + j) + 85,
                )
            ]
        )
        if j % 8 == 7:
            print("completed", j + 1, flush=True)
    np.savez_compressed(
        OUT / args.output, objects=objects, clips=clips, trays=trays, pushes=pushes
    )
    p.disconnect()


if __name__ == "__main__":
    main()
