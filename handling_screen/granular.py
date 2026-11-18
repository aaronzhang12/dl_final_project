"""Screen a fixed gravity feeder for heterogeneous grains. Millimetres and seconds."""

import argparse
from pathlib import Path
import numpy as np
import pymunk as pm
from PIL import Image, ImageDraw

D = Path(__file__).resolve().parent


def material(j):
    g = j // 4
    rng = np.random.default_rng(61030 + g)
    return (
        g % 4,
        rng.uniform(4.3, 6.5),
        rng.uniform(0.60, 1.0),
        rng.uniform(0.06, 0.20),
        (0.22, 0.48, 0.76, 1.05)[j % 4] * rng.uniform(0.92, 1.08),
        rng.uniform(0.04, 0.26),
    )


def sim(mat, seed, mode, diameter, rate=240, capture=False, program=None):
    family, radius, aspect, spread, friction, elasticity = mat
    rng = np.random.default_rng(seed)
    s = pm.Space()
    s.gravity = (0, -9810)
    s.iterations = 20
    s.collision_slop = 0.08

    def segment(a, b):
        sh = pm.Segment(s.static_body, a, b, 0.6)
        sh.friction = 0.70
        sh.elasticity = 0.04
        s.add(sh)
        return sh

    gap = diameter / 2
    for sign in (-1, 1):
        segment((sign * gap, 30), (sign * 60, 87))
        segment((sign * 60, 87), (sign * 60, 170))
    gate = segment((-gap, 30), (gap, 30))
    items = []
    for i in range(30):
        rad = radius * rng.uniform(1 - spread, 1 + spread)
        mass = (rad / radius) ** 2
        if family == 0:
            b = pm.Body(mass, pm.moment_for_circle(mass, 0, rad))
            sh = pm.Circle(b, rad)
        else:
            n = (0, 4, 6, 3)[family]
            angles = np.arange(n) * 2 * np.pi / n
            pts = list(zip(rad * np.cos(angles), rad * aspect * np.sin(angles)))
            b = pm.Body(mass, pm.moment_for_poly(mass, pts))
            sh = pm.Poly(b, pts, radius=0.15)
        b.position = (
            -43 + (i % 6) * 17 + rng.uniform(-1.4, 1.4),
            97 + (i // 6) * 17 + rng.uniform(-1, 1),
        )
        b.angle = rng.uniform(-np.pi, np.pi)
        sh.friction = friction
        sh.elasticity = elasticity
        s.add(b, sh)
        items.append(sh)
    for _ in range(round(0.65 * rate)):
        s.step(1 / rate)

    if mode == "dose":
        s.remove(gate)
        actuator = pm.Body(body_type=pm.Body.KINEMATIC)
        gate = pm.Segment(actuator, (-gap, 30), (gap, 30), 0.6)
        gate.friction = 0.70
        s.add(actuator, gate)
    if mode == "rake":
        actuator = pm.Body(body_type=pm.Body.KINEMATIC)
        actuator.position = (-11, 112)
        rake = pm.Circle(actuator, 3.5)
        rake.friction = 0.70
        s.add(actuator, rake)

    def frame():
        im = Image.new("RGB", (96, 96), (217, 220, 224))
        draw = ImageDraw.Draw(im)

        def xy(pt):
            return (48 + pt[0] * 0.68, 94 - pt[1] * 0.57)

        for sign in (-1, 1):
            draw.line(
                [xy((sign * gap, 30)), xy((sign * 60, 87)), xy((sign * 60, 164))],
                fill=(60, 65, 69),
                width=2,
            )
        for sh in items:
            if sh.body.position.y < 0:
                continue
            if isinstance(sh, pm.Circle):
                x, y = xy(sh.body.position)
                rx, ry = sh.radius * 0.68, sh.radius * 0.57
                draw.ellipse(
                    (x - rx, y - ry, x + rx, y + ry),
                    fill=(42, 111, 170),
                    outline=(26, 60, 91),
                )
            else:
                pts = [xy(sh.body.local_to_world(v)) for v in sh.get_vertices()]
                draw.polygon(pts, fill=(42, 111, 170), outline=(26, 60, 91))
        if mode == "rake":
            x, y = xy(actuator.position)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(184, 79, 31))
        if mode == "dose":
            draw.line(
                [
                    xy(actuator.local_to_world(gate.a)),
                    xy(actuator.local_to_world(gate.b)),
                ],
                fill=(184, 79, 31),
                width=2,
            )
        return np.asarray(im)

    if mode == "flow":
        s.remove(gate)
    times = set(np.linspace(0, rate - 1, 16).astype(int))
    frames = []
    close_time = 0.82
    for i in range(rate):
        t = i / rate
        if mode == "rake":
            actuator.velocity = (
                (0, -160)
                if t < 0.35
                else ((90, 0) if t < 0.65 else (0, 160) if t < 0.95 else (0, 0))
            )
        if mode == "dose":
            hold, shake = program[:2]
            if len(program) == 3:
                # Idealized receiver load cell sampled at 30 Hz.
                if 0.1 <= t < close_time and i % round(rate / 30) == 0:
                    observed = sum(
                        sh.body.mass for sh in items if sh.body.position.y < 20
                    ) / sum(sh.body.mass for sh in items)
                    if observed >= program[2]:
                        close_time = t
                hold = close_time - 0.10
            speed = (diameter + 3) / 0.10
            actuator.velocity = (
                speed if t < 0.1 else -speed if 0.1 + hold <= t < 0.2 + hold else 0,
                0,
            )
            accel = shake * np.sin(2 * np.pi * 3 * t) if t < 0.2 + hold else 0
        elif mode == "tap":
            accel = 6800 * np.sin(t * np.pi / 0.10) if t < 0.10 else 0
        elif mode == "rock":
            accel = 8200 * np.sin(2 * np.pi * 2.5 * t) if t < 0.8 else 0
        else:
            accel = 0
        s.gravity = (accel, -9810)
        if (mode not in ("flow", "dose") or capture) and i in times:
            frames.append(frame())
        s.step(1 / rate)
    dose = sum(sh.body.mass for sh in items if sh.body.position.y < 20) / sum(
        sh.body.mass for sh in items
    )
    return frames, dose


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, default=36)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--rate", type=int, default=240)
    parser.add_argument("--output", default="granular.npz")
    args = parser.parse_args()
    films = []
    labels = []
    materials = []
    for j in range(args.start * 4, (args.start + args.groups) * 4):
        mat = material(j)
        materials.append(mat)
        films.append(
            [
                sim(mat, 3100 + j * 9 + r, m, 24, rate=args.rate)[0]
                for r, m in enumerate(("tap", "rock"))
            ]
        )
        labels.append(
            [
                [
                    sim(mat, 8100 + j * 7 + r, "flow", diam, rate=args.rate)[1]
                    for diam in (20, 28, 36)
                ]
                for r in range(4)
            ]
        )
        if j % 16 == 15:
            print(j + 1, flush=True)
    np.savez_compressed(
        D / args.output, films=films, labels=labels, materials=materials
    )


if __name__ == "__main__":
    main()
