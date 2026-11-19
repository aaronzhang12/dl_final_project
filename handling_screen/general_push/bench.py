"""Unobstructed straight-line pushes on scanned household footprints, SI units."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import math
from pathlib import Path
import sys

import numpy as np
import pymunk as pm

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "container_push"))
from simulator import (  # noqa: E402
    SHAPES,
    build as scan_build,
    pivot,
    render,
    speeds,
    TIP,
)

BANK = D.parent / "data" / "general-push"
A = np.array(
    list(
        product(
            (-0.57, 0, 0.57),
            (-0.32, 0, 0.32),
            (0.065, 0.105, 0.145),
            (0.16, 0.32, 0.48),
        )
    )
)
PROBES = [(-0.34, 0.12, 0.037, 0.22), (0.34, -0.12, 0.046, 0.36)]
GOALS = np.array(
    list(product((0.075, 0.120), (-0.020, 0, 0.020), np.deg2rad((-25, 0, 25))))
)
# Disjoint, recognizable groups. Similar containers cannot appear in the training partition of that fold.
FOLDS = [[0, 3, 6, 11], [1, 2, 5, 12], [4, 8, 13], [7, 10, 14, 17], [9, 15, 16, 18]]
assert sorted(sum(FOLDS, [])) == list(range(len(SHAPES)))


def setup(i, j):
    spec = scan_build(i, 200 + j)
    hull = spec[2]
    # Equal area cells approximate the continuous support footprint.
    low, high = hull.min(0), hull.max(0)
    q = (np.arange(7) + 0.5) / 7
    pts = np.array(
        list(product(low[0] + q * (high - low)[0], low[1] + q * (high - low)[1]))
    )
    edges = np.roll(hull, -1, axis=0) - hull
    inside = (np.cross(edges[None], pts[:, None] - hull[None]) >= -1e-10).all(1)
    pts = pts[inside]
    assert len(pts) >= 10
    r = np.random.default_rng(563311 + i * 1009 + j)
    grad = r.uniform(-1.15, 1.15, 2) if j >= 4 and j not in (40, 41) else np.zeros(2)
    logits = ((pts - (low + high) / 2) / ((high - low) / 2)) @ grad
    weight = np.exp(logits)
    weight /= weight.sum()
    center = weight @ pts
    mass = r.uniform(0.12, 0.80)
    mu = r.uniform(0.17, 0.65)
    return spec, pts, weight, center, mass, mu


def contact_geometry(hull, offset, side=0):
    phi = side * math.pi / 2
    tangent = np.array([-math.sin(phi), math.cos(phi)])
    heights = hull @ tangent
    aim_y = offset * min(heights.max(), -heights.min())
    wall = pm.Poly(pm.Body(body_type=pm.Body.STATIC), hull.tolist(), radius=0.0003)
    wall.cache_bb()
    ray_a = pm.Vec2d(-0.5, aim_y).rotated(phi)
    ray_b = pm.Vec2d(0.5, aim_y).rotated(phi)
    return wall.segment_query(ray_a, ray_b, 0)


def run(
    setting, cmd, seed, *, capture=False, rate=240, start=None, side=0, boundary=None
):
    spec, pts, weights, com, mass, mu = setting
    hull = spec[2]
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(-1, 1, 4)
    if start is None:
        start = (0.0, 0.0, 0.0)
    angle0 = start[2]
    comlocal = pm.Vec2d(*com)
    origin = pm.Vec2d(*start[:2])
    space = pm.Space()
    space.iterations = 14
    space.collision_slop = 0.00006
    moment = mass * (weights * ((pts - com) ** 2).sum(1)).sum()
    shell = pm.Body(mass, moment)
    shell.angle = angle0
    shell.position = origin + comlocal.rotated(angle0)
    if boundary is None:
        outer = pm.Poly(shell, (hull - com).tolist(), radius=0.0003)
        outer.friction = 0.56
        space.add(shell, outer)
    else:
        space.add(shell)
        boundary.add(space, shell, com)
    for q, w in zip(pts, weights):
        pivot(
            space,
            space.static_body,
            shell,
            (0, 0),
            tuple(q - com),
            w * mass * mu * 9.81,
        )
    # Choose an actual boundary point first; the heading is an independent control.
    offset, incidence, length, speed = cmd
    query = contact_geometry if boundary is None else boundary.hit
    hit = query(hull, offset + 0.013 * jitter[0], side)
    normal = hit.normal
    direction = (-normal).rotated(incidence + 0.009 * jitter[1])
    approach = (
        direction if boundary is None else pm.Vec2d(1, 0).rotated(side * math.pi / 2)
    )
    initial = hit.point + normal * TIP - approach * 0.002
    finger = pm.Body(body_type=pm.Body.KINEMATIC)
    finger.position = origin + initial.rotated(angle0)
    direction = direction.rotated(angle0)
    pad = pm.Circle(finger, TIP)
    pad.friction = 0.65
    space.add(finger, pad)
    length *= 1 + 0.012 * jitter[2]
    duration = length / speed
    steps = round((duration + 0.75) * rate)
    samples = set(np.rint(np.linspace(0, steps, 18)).astype(int)) if capture else set()
    frames = []
    active = True
    for k, v in enumerate(speeds(duration, length, steps, rate, False)):
        if k in samples or k == steps:
            pos = shell.local_to_world(-comlocal)
            pose = [pos.x, pos.y, shell.angle]
            if k in samples:
                frames.append(
                    pose
                    + (
                        [finger.position.x, finger.position.y]
                        if active
                        else [np.nan, np.nan]
                    )
                    + [np.nan] * 3
                    + [0, 0]
                )
        if k == steps:
            break
        if k >= round(duration * rate):
            if active:
                space.remove(finger, pad)
                active = False
        else:
            finger.velocity = direction * float(v)
        space.step(1 / rate)
    return np.array(pose), np.array(frames)


def collect(i):
    dst = BANK / f"general-{i:02}.npz"
    if dst.exists():
        return dst.name
    poses = []
    videos = []
    traits = []
    for j in range(24):
        setting = setup(i, j)
        spec = setting[0]
        span = max(0.32, SHAPES[i]["sprite_span_m"] * spec[1] + 0.135)
        seq = []
        for h, cmd in enumerate(PROBES):
            _, frames = run(setting, cmd, 382000 + 50 * i + 3 * j + h, capture=True)
            seq.append(
                [np.asarray(render(spec, s, size=64, span=span)) for s in frames]
            )
        videos.append(seq)
        poses.append(
            [
                [run(setting, cmd, 551400 + 53 * i + 2 * j + r)[0] for cmd in A]
                for r in (0, 1)
            ]
        )
        traits.append([*setting[3], setting[4], setting[5], span])
    tmp = dst.with_suffix(".partial.npz")
    np.savez_compressed(tmp, poses=poses, clips=np.uint8(videos), traits=traits)
    tmp.replace(dst)
    return dst.name


if __name__ == "__main__":
    BANK.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for name in pool.map(collect, range(len(SHAPES))):
            print(name, flush=True)
