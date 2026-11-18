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


def sim(mat, seed, mode, diameter, rate=240, capture=False):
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
        return np.asarray(im)

    if mode == "flow":
        s.remove(gate)
    times = set(np.linspace(0, rate - 1, 16).astype(int))
    frames = []
    for i in range(rate):
        t = i / rate
        if mode == "tap":
            accel = 6800 * np.sin(t * np.pi / 0.10) if t < 0.10 else 0
        elif mode == "rock":
            accel = 8200 * np.sin(2 * np.pi * 2.5 * t) if t < 0.8 else 0
        else:
            accel = 0
        s.gravity = (accel, -9810)
        if (mode != "flow" or capture) and i in times:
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
