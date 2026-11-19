"""Continuous straight pushes on the original PyBullet scene. Distances in mm, angles in degrees."""

from pathlib import Path
import sys
import os
import numpy as np
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "zero_shot")]
from collect import reset_scene, body, p  # noqa: E402
from bank import objects, FAMILIES, GOALS as ORIGINAL  # noqa: E402, F401

OUT = Path(os.environ.get("CONTINUOUS_OUT", HERE)).resolve()
DATA = Path(
    os.environ.get("CONTINUOUS_DATA", HERE.parent / "data" / "continuous-v2")
).resolve()
RATE = 360
RANGES = np.array([[-0.72, 0.72], [-24, 24], [85, 155], [0.28, 0.62]])
OLD = np.column_stack([ORIGINAL[:, :2], np.rad2deg(ORIGINAL[:, 2])])
FULL = np.array([0.19, 0, 132, 0.34])
SPLITS = {
    k: [g for g in range(a, b) if g % 5 in FAMILIES]
    for k, a, b in (
        ("dev", 71000, 71010),
        ("train", 71100, 71180),
        ("val", 71200, 71225),
        ("test", 71300, 71350),
    )
}


def sobol(n, d, seed):
    return qmc.Sobol(d, scramble=True, seed=seed).random_base2(
        int(np.ceil(np.log2(n)))
    )[:n]


def commands(n, seed):
    return RANGES[:, 0] + sobol(n, 4, seed) * np.ptp(RANGES, axis=1)


REF = commands(64, 492)
BANK = np.vstack([REF, commands(448, 493)])


def seed(g, slot):
    return g * 10000 + slot


def poly(obj):
    k, x, y, h = obj[:4]
    if k == 1:
        a = np.arange(96) * 2 * np.pi / 96
        return np.column_stack([np.cos(a), np.sin(a)]) * y
    if k == 0:
        arr = [[-x, -y], [x, -y], [x, y], [-x, y]]
    if k == 3:
        arr = [[-x, -y], [x, -y], [0, y]]
    if k == 4:
        arr = [[-x, -y], [0.5 * x, -y], [x, -0.5 * y], [x, y], [-x, 0.6 * y]]
    return np.asarray(arr) - np.mean(arr, axis=0)


def rotate(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def camera(size):
    w, h = size
    view = p.computeViewMatrix([0.068, 0, 0.58], [0.068, 0, 0], [0, 1, 0])
    # Keep horizontal field of view constant at the two aspect ratios.
    fov = np.rad2deg(2 * np.arctan(0.175 / 0.58 * h / w))
    proj = p.computeProjectionMatrixFOV(fov, w / h, 0.01, 2)
    return view, proj


def photo(size):
    w, h = size
    return (
        np.asarray(
            p.getCameraImage(
                w,
                h,
                *camera(size),
                renderer=p.ER_TINY_RENDERER,
                flags=p.ER_NO_SEGMENTATION_MASK
            )[2],
            dtype=np.uint8,
        )
        .reshape(h, w, 4)[:, :, :3]
        .copy()
    )


def rollout(
    obj, reset, cmd=None, mode="stroke", size=(96, 96), frames=0, contact=False
):
    rng, target, tray, pos, yaw, _, center = reset_scene(obj, reset, RATE)
    start = center()
    start_yaw = p.getEulerFromQuaternion(p.getBasePositionAndOrientation(target)[1])[2]
    if mode == "view":
        return photo(size)
    objpoly = rotate(poly(obj), start_yaw)
    if mode == "nudge":
        # Exact original off-center probe origin, randomization and time law.
        frac, deg, length, duration = 0.0, 0.0, 45.0, 0.30
    else:
        frac, deg, length, duration = cmd
    length *= 0.001 * rng.uniform(0.98, 1.02)
    direction = np.array([np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))])
    normal = np.array([-direction[1], direction[0]])
    jitter = rng.uniform(-0.0015, 0.0015)
    if mode == "nudge":
        origin = np.array(
            [pos[0] + poly(obj)[:, 0].min() - 0.011, pos[1] + 0.012 + jitter, obj[3]]
        )
    else:
        # Approach the first boundary intersection of the cross-section along the push ray.
        uv = np.column_stack([objpoly @ direction, objpoly @ normal])
        v = uv[:, 1]
        cross = (v.min() + v.max()) / 2 + frac * (v.max() - v.min()) / 2 + jitter
        # Start the spherical tip behind the support plane of the ENTIRE silhouette.
        # Backing off just from the ray intersection permits overlap on slanted edges.
        origin = np.r_[
            start[:2] + direction * (uv[:, 0].min() - 0.014) + normal * cross, obj[3]
        ]
    mover = body(p.GEOM_SPHERE, dict(radius=0.010), 0, origin, [0.85, 0.35, 0.10, 1])
    clearance = (
        min((v[8] for v in p.getClosestPoints(target, mover, 0.15)), default=0.15)
        if contact
        else None
    )
    hold = 0.30 if mode == "nudge" else 0.45
    steps = round((duration + hold) * RATE)
    # Same cosine time law as the original executor.
    t = np.minimum(np.arange(steps + 1) / (RATE * duration), 1)
    displacement = (1 - np.cos(np.pi * t)) * 0.5 * length
    direction = np.r_[direction, 0.0]
    positions = origin + displacement[:, None] * direction
    speeds = np.diff(displacement)[:, None] * RATE * direction
    sample = set(np.linspace(0, steps, frames).round().astype(int)) if frames else set()
    pics = []
    touched = False
    for i in range(steps):
        if i in sample:
            pics.append(photo(size))
        p.resetBasePositionAndOrientation(mover, positions[i], [0, 0, 0, 1])
        p.resetBaseVelocity(mover, speeds[i])
        p.stepSimulation()
        if contact and not touched:
            touched = bool(p.getContactPoints(target, mover))
    if steps in sample:
        pics.append(photo(size))
    orn = p.getEulerFromQuaternion(p.getBasePositionAndOrientation(target)[1])
    final = center()
    pose = np.r_[1000 * (final - start)[:2], np.rad2deg(orn[2] - yaw)]
    return (
        pose,
        np.asarray(pics),
        dict(
            contact=touched,
            clearance_m=clearance,
            start=start.tolist(),
            yaw=yaw,
            initial_heading=start_yaw,
            final=final.tolist(),
            final_heading=orn[2],
            tilt_deg=np.rad2deg(max(abs(orn[0]), abs(orn[1]))),
            duration_s=steps / RATE,
        ),
    )


def metrics(obj, pose, goal):
    delta = np.asarray(pose) - np.asarray(goal)
    xy = np.linalg.norm(delta[..., :2], axis=-1)
    period = 180 if obj[0] == 0 else 360
    yaw = abs((delta[..., 2] + period / 2) % period - period / 2)
    if obj[0] == 1:
        yaw = np.zeros_like(yaw)
    err = np.hypot(xy, 2000 * obj[1] * np.sin(np.deg2rad(yaw) / 2))
    return np.stack([err, xy, yaw, (xy <= 20) & (yaw <= 20)], -1)


def loadcfg():
    import json

    return json.loads((OUT / "settings.json").read_text())


def parallel(fn, args):
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(6, initializer=p.connect, initargs=(p.DIRECT,)) as pool:
        return list(pool.map(fn, args))
