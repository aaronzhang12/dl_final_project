"""Tilt an open scoop above a fixed receiver and measure retained mass after settling."""

from feeder import material, D, np
from itertools import product
import pymunk as pm
from PIL import Image, ImageDraw

A = list(product((100, 135), (0.28, 0.70), (-12, 12, 36)))


def sim(mat, seed, action, rate, capture=False):
    family, radius, aspect, spread, friction, elasticity = mat
    rng = np.random.default_rng(seed)
    s = pm.Space()
    s.iterations = 25
    s.collision_slop = 0.08
    s.gravity = (0, -9810)
    angle, duration, xlip = action
    scoop = pm.Body(body_type=pm.Body.KINEMATIC)
    scoop.position = (xlip, 143)
    s.add(scoop)
    segments = []

    def wall(body, a, b):
        v = pm.Segment(body, a, b, 1.0)
        v.friction = 0.7
        v.elasticity = 0.04
        s.add(v)
        segments.append(v)

    wall(scoop, (-93, -29), (0, -29))
    wall(scoop, (0, -29), (0, 0))
    wall(scoop, (-93, -29), (-93, 9))
    for a, b in [((13, 29), (13, 0)), ((13, 0), (73, 0)), ((73, 0), (73, 29))]:
        wall(s.static_body, a, b)
    grains = []
    for i in range(15):
        rad = radius * rng.uniform(1 - spread, 1 + spread)
        mass = (rad / radius) ** 2
        if family == 0:
            body = pm.Body(mass, pm.moment_for_circle(mass, 0, rad))
            grain = pm.Circle(body, rad)
        else:
            t = np.arange((0, 4, 6, 3)[family]) * 2 * np.pi / (0, 4, 6, 3)[family]
            pts = list(zip(rad * np.cos(t), rad * aspect * np.sin(t)))
            body = pm.Body(mass, pm.moment_for_poly(mass, pts))
            grain = pm.Poly(body, pts, radius=0.15)
        body.position = (
            xlip - 83 + (i % 5) * 16 + rng.uniform(-0.7, 0.7),
            145 + (i // 5) * 17 + rng.uniform(-1, 1),
        )
        body.angle = rng.uniform(-np.pi, np.pi)
        grain.friction = friction
        grain.elasticity = elasticity
        s.add(body, grain)
        grains.append(grain)
    for _ in range(round(0.6 * rate)):
        s.step(1 / rate)
    frames = []
    steps = round(1.85 * rate)
    times = set(np.linspace(0, steps - 1, 16).astype(int))
    for i in range(steps):
        t = i / rate
        scoop.angular_velocity = (
            -np.deg2rad(angle) * np.pi / (2 * duration) * np.sin(np.pi * t / duration)
            if t < duration
            else 0
        )
        if capture and i in times:
            im = Image.new("RGB", (240, 170), (226, 228, 226))
            draw = ImageDraw.Draw(im)

            def xy(pt):
                return (95 + 0.84 * pt.x, 163 - 0.84 * pt.y)

            for v in segments:
                draw.line(
                    [xy(v.body.local_to_world(v.a)), xy(v.body.local_to_world(v.b))],
                    fill=(139, 73, 38) if v.body == scoop else (37, 65, 43),
                    width=3,
                )
            for v in grains:
                if v.body.position.y < 0:
                    continue
                if isinstance(v, pm.Circle):
                    x, y = xy(v.body.position)
                    r = v.radius * 0.84
                    draw.ellipse((x - r, y - r, x + r, y + r), fill=(42, 111, 170))
                else:
                    draw.polygon(
                        [xy(v.body.local_to_world(pt)) for pt in v.get_vertices()],
                        fill=(42, 111, 170),
                    )
            frames.append(np.asarray(im))
        s.step(1 / rate)
    total = sum(v.body.mass for v in grains)
    retained = (
        sum(
            v.body.mass
            for v in grains
            if 13 < v.body.position.x < 73 and 0 < v.body.position.y < 29
        )
        / total
    )
    return frames, retained


def main():
    y = []
    for j in range(224):
        mat = material(1000 + j)
        y.append(
            [
                [sim(mat, 70191 + 5 * j + r, a, 240 if j < 144 else 360)[1] for a in A]
                for r in range(3)
            ]
        )
        if j % 32 == 31:
            print(j + 1, flush=True)
    np.save(D / "scoop.npy", y)


if __name__ == "__main__":
    main()
