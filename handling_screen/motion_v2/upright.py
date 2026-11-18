"""Side-view sliding carton with an insert constrained to a rail in its own body frame."""

import numpy as np
import pymunk as pm
from PIL import Image, ImageDraw
from pathlib import Path
from itertools import product

D = Path(__file__).resolve().parent
A = list(product((0.20, 0.55, 0.82), (85.0, 125.0, 165.0), (0.24, 0.60)))


def object_at(j):
    r = np.random.default_rng(96203 + j // 4)
    w, h = r.uniform(36, 65), r.uniform(58, 106)
    return (
        w,
        h,
        r.uniform(0.09, 0.18),
        r.uniform(0.10, 0.28),
        r.uniform(0.52, 0.84) * h,
        (0.25, 0.88)[j % 4 // 2],
        (0.8, 68.0)[j % 2],
        r.uniform(0.12, 0.34) * w,
    )


def sim(
    obj,
    seed,
    mode,
    action=None,
    rate=240,
    movie=False,
    finish=None,
    compliant=False,
    telemetry=False,
):
    w, h, m, bm, level, mu, k, gap = obj
    r = np.random.default_rng(seed)
    s = pm.Space()
    s.gravity = (0, -9810)
    s.iterations = 30
    s.collision_slop = 0.03
    floor = pm.Segment(s.static_body, (-400, 0), (650, 0), 0.4)
    floor.friction = 0.85
    s.add(floor)
    shell = pm.Body(m, pm.moment_for_box(m, (w, h)))
    shell.position = (r.uniform(-1, 1), h / 2 + 0.6)
    hull = pm.Poly.create_box(shell, (w, h), radius=0.25)
    hull.friction = mu
    hull.elasticity = 0.04
    s.add(shell, hull)
    ball = pm.Body(bm, pm.moment_for_circle(bm, 0, 3))
    local_y = level - h / 2
    ball.position = shell.local_to_world((0, local_y))
    s.add(ball)
    rail = pm.GrooveJoint(shell, ball, (-gap, local_y), (gap, local_y), (0, 0))
    spring = pm.DampedSpring(shell, ball, (0, local_y), (0, 0), 0, k, 0.22)
    s.add(rail, spring)
    for _ in range(rate // 5):
        s.step(1 / rate)
    initial = shell.position.x
    height, stroke, duration = (0.74, 24.0, 0.16) if action is None else action
    finger = pm.Body(body_type=pm.Body.KINEMATIC)
    finger.position = (initial - w / 2 - 4.8, height * h + r.uniform(-0.5, 0.5))
    origin = finger.position
    if compliant:
        finger = pm.Body(0.09, pm.moment_for_circle(0.09, 0, 4))
        finger.position = origin
    tip = pm.Circle(finger, 4)
    tip.friction = 0.55
    if mode != "rock":
        s.add(finger, tip)
    span = duration + 0.65 if mode == "move" else 0.8
    if finish is not None:
        low = pm.Body(body_type=pm.Body.KINEMATIC)
        low.position = (initial - w / 2 - 6, 8)
        low_origin = low.position
        if compliant:
            low = pm.Body(0.09, pm.moment_for_circle(0.09, 0, 4))
            low.position = low_origin
        pad = pm.Circle(low, 4)
        pad.friction = 0.55
        s.add(low, pad)
        begin = duration + 0.20
        secondary_duration = 0.45
        span = begin + secondary_duration + 0.65
    frames = []
    times = set(np.linspace(0, round(rate * span) - 1, 12).astype(int))

    def drive(body, start, stroke, duration, t):
        u = np.clip(t / duration, 0, 1)
        speed = stroke * np.pi / (2 * duration) * np.sin(np.pi * u)
        if not compliant:
            body.velocity = (speed, 0)
            return
        target = start + (0.5 * stroke * (1 - np.cos(np.pi * u)), 0)
        effort = (
            700 * (target - body.position)
            + 12 * (pm.Vec2d(speed, 0) - body.velocity)
            + pm.Vec2d(0, 9810 * body.mass)
        )
        if effort.length > 12000:
            effort = effort.normalized() * 12000
        body.force = effort

    first_end = None
    for i in range(round(rate * span)):
        t = i / rate
        if mode == "rock":
            s.gravity = (5400 * np.sin(2 * np.pi * 2.5 * t) if t < 0.4 else 0, -9810)
        else:
            if i == round(rate * duration):
                s.remove(tip, finger)
            if t < duration:
                drive(finger, origin, stroke, duration, t)
        if finish is not None:
            phase = (t - begin) / secondary_duration
            if phase < 1:
                drive(low, low_origin, finish, secondary_duration, max(0, t - begin))
            if i == round((begin + secondary_duration) * rate):
                s.remove(pad, low)
        if (mode != "move" or movie) and i in times:
            width = 256 if movie else 80
            scale = 0.84 if movie else 0.55
            left = 40
            im = Image.new("RGB", (width, 96), (225, 228, 229))
            draw = ImageDraw.Draw(im)

            def xy(v):
                return (left + scale * v.x, 94 - scale * v.y)

            verts = [xy(shell.local_to_world(v)) for v in hull.get_vertices()]
            draw.polygon(verts, fill=(37, 103, 162))
            draw.line([verts[0], verts[1]], fill=(11, 36, 58), width=2)
            if tip in s.shapes:
                a, b = xy(finger.position)
                draw.ellipse((a - 2, b - 2, a + 2, b + 2), fill=(193, 87, 33))
            if finish is not None and pad in s.shapes:
                a, b = xy(low.position)
                draw.ellipse((a - 3, b - 3, a + 3, b + 3), fill=(195, 90, 30))
            if movie:
                draw.line(
                    (
                        left + scale * (initial + 120),
                        90,
                        left + scale * (initial + 120),
                        95,
                    ),
                    fill="red",
                    width=3,
                )
            frames.append(
                np.asarray(im.resize((64, 64))) if not movie else np.asarray(im)
            )
        s.step(1 / rate)
        if (
            telemetry
            and first_end is None
            and abs(shell.world_to_local(ball.position).x) >= gap * 0.98
        ):
            first_end = (shell.position.x, (i + 1) / rate)
    angle = abs(np.arctan2(np.sin(shell.angle), np.cos(shell.angle)))
    if telemetry:
        return [
            shell.position.x - initial,
            angle,
            float(first_end is not None),
            shell.position.x - first_end[0] if first_end else np.nan,
            first_end[1] if first_end else np.nan,
        ]
    return frames, [shell.position.x - initial, angle]


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=240)
    parser.add_argument("--output", default="upright.npz")
    args = parser.parse_args()
    clips = []
    out = []
    objs = []
    for j in range(args.start, args.start + args.count):
        obj = object_at(j)
        objs.append(obj)
        rate = 240 if j < 160 else 360
        clips.append(
            [sim(obj, 1902 + 9 * j, t, rate=rate)[0] for t in ("nudge", "rock")]
        )
        out.append(
            [
                [sim(obj, 26201 + 7 * j + r, "move", a, rate)[1] for a in A]
                for r in range(2)
            ]
        )
        if j % 40 == 39:
            print(j + 1, flush=True)
    np.savez_compressed(D / args.output, clips=clips, out=out, objects=objs)


if __name__ == "__main__":
    main()
