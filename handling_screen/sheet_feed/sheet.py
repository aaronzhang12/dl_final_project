"""Planar six-link bending model with gravity, a clamped end and physical guide jaws."""

from pathlib import Path
import math
import numpy as np
import pymunk as pm
from PIL import Image, ImageDraw

D = Path(__file__).resolve().parent
BANK = D.parent / "data" / "sheet-feed"
N = 6
GAP = 0.005
JAW = 0.029
DEADLINE = 1.42
RATE = 900


def blanks(groups):
    props = []
    ids = []
    for i in groups:
        rng = np.random.default_rng(1513 + i)
        length, density, damping, curve = rng.uniform(
            [0.088, 0.032, 0.65, -0.7], [0.118, 0.057, 1.3, 0.7]
        )
        floppy, stiff = rng.uniform(0.000065, 0.000155), rng.uniform(0.00033, 0.00075)
        slip, grip = rng.uniform(0.12, 0.30), rng.uniform(0.58, 0.88)
        for stock in range(2):
            for surface in range(2):
                props.append(
                    (
                        length,
                        density,
                        damping,
                        curve,
                        [floppy, stiff][stock],
                        [slip, grip][surface],
                    )
                )
                ids.append(4 * i + 2 * stock + surface)
    return np.array(props), np.array(ids)


def menu(seed, n=28):
    rng = np.random.default_rng(seed)
    q = np.column_stack([(rng.permutation(n) + rng.random(n)) / n for _ in range(3)])
    return [-0.012, -0.15, 0.40] + q * np.array([0.065, 0.88, 0.50])


def smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def execute(
    props,
    cmd,
    seed,
    probe=None,
    rate=RATE,
    capture=False,
    feedback=False,
    links=N,
    thickness=0.0011,
):
    L, density, damping, curvature, rigidity, friction = props
    height, angle, duration = cmd
    ds = L / links
    rng = np.random.default_rng(int(seed))
    y0 = rng.uniform(-0.0008, 0.0008)
    yaw0 = rng.uniform(-0.013, 0.013)
    start = -L - 0.030
    space = pm.Space()
    space.gravity = 0, -9.81
    space.iterations = 24
    space.collision_slop = 0.00008
    root = pm.Body(body_type=pm.Body.KINEMATIC)
    root.position = start, y0
    space.add(root)
    prev = root
    prev_end = (0, 0)
    segments = []
    for i in range(links):
        mass = density * ds
        body = pm.Body(
            mass, pm.moment_for_segment(mass, (-ds / 2, 0), (ds / 2, 0), thickness / 2)
        )
        body.angle = yaw0
        body.position = (
            start + (i + 0.5) * ds * math.cos(yaw0),
            y0 + (i + 0.5) * ds * math.sin(yaw0),
        )
        shape = pm.Segment(body, (-ds / 2, 0), (ds / 2, 0), thickness / 2)
        shape.filter = pm.ShapeFilter(group=1)
        shape.friction = friction
        hinge = pm.PivotJoint(prev, body, prev_end, (-ds / 2, 0))
        # Clamp boundary is a half-cell from the first link center.
        k = rigidity / ds * (2 if i == 0 else 1)
        damp = damping * 0.70 * math.sqrt(k * body.moment)
        spring = pm.DampedRotarySpring(prev, body, curvature * ds, k, damp)
        space.add(body, shape, hinge, spring)
        segments.append(body)
        prev, prev_end = body, (ds / 2, 0)
    if probe is None:
        for side in (-1, 1):
            # Slightly rounded edges, dimensions in meters.
            poly = pm.Poly(
                space.static_body,
                [
                    (0, side * GAP),
                    (0.10, side * GAP),
                    (0.10, side * JAW),
                    (0, side * JAW),
                ],
                radius=0.00035,
            )
            poly.friction = 0.80
            space.add(poly)
    dt = 1 / rate
    slow = feedback == "slow"
    stop = 4.2 if slow else 1.02 if probe else DEADLINE
    count = 17 if probe else 49
    sample = set(np.rint(np.linspace(0, round(stop * rate), count)).astype(int))
    follow = 0.0
    trim = 0.0
    commanded_height = commanded_pitch = 0.0
    sensed_error = vertical_velocity = 0.0
    bypass = False
    frames = []
    tip = segments[-1]
    root.angle = yaw0

    def target(t):
        if probe == "sag":
            return start, y0, yaw0
        if probe == "flick":
            phase = np.clip((t - 0.16) / 0.27, 0.0, 1.0)
            return start, y0, yaw0 + 0.42 * math.sin(math.pi * phase) ** 2
        if slow:
            return (
                start + 0.074 * smooth((t - 2.10) / 1.65),
                y0 + follow,
                yaw0 + angle * smooth((t - 0.15) / 0.75),
            )
        lift = smooth((t - 0.13) / 0.32)
        advance = smooth((t - 0.46) / duration)
        y = np.clip(y0 + height * lift + follow, -0.012, 0.053)
        return start + 0.074 * advance, y, yaw0 + angle * lift + trim

    for step in range(round(stop * rate) + 1):
        t = step * dt
        tx, ty = tip.local_to_world((ds / 2, 0))
        if tx >= 0 and abs(ty) > JAW:
            bypass = True
        if capture and step in sample:
            frames.append(
                [tuple(root.position)]
                + [tuple(b.local_to_world((ds / 2, 0))) for b in segments]
            )
        if step == round(stop * rate):
            break
        if feedback is True and step % round(rate / 30) == 0 and t >= 0.13:
            measured = round(ty * 2000) / 2000
            follow = np.clip(
                follow - np.clip(0.50 * measured, -0.0045, 0.0045), -0.065, 0.065
            )
        if feedback == "pose":
            if step % round(rate / 30) == 0 and t >= 0.13 and tx < 0.006:
                # Camera surrogate at 30 Hz, quantized to 0.5 mm and one degree.
                observed_y = round(ty * 2000) / 2000
                tangent = math.radians(round(math.degrees(tip.angle)))
                delta = np.clip(-0.24 * tangent, -0.065, 0.065)
                commanded_pitch = np.clip(trim + delta, -0.15 - angle, 0.73 - angle)
                commanded_height = np.clip(
                    follow - 0.50 * observed_y - (tx - root.position.x) * delta,
                    -0.012 - height,
                    0.053 - height,
                )
            # Smooth physical trim to avoid single-timestep impulses.
            follow += np.clip(commanded_height - follow, -0.12 * dt, 0.12 * dt)
            trim += np.clip(commanded_pitch - trim, -2.2 * dt, 2.2 * dt)
        if slow:
            if step % round(rate / 30) == 0 and t >= 0.25:
                measured = round(ty * 2000) / 2000
                sensed_error = 0.75 * sensed_error + 0.25 * measured
                vertical_velocity = (
                    np.clip(-duration * sensed_error, -0.04, 0.04)
                    if tx < 0.005
                    else 0.0
                )
            follow = np.clip(follow + dt * vertical_velocity, -0.012 - y0, 0.053 - y0)
        nx, ny, na = target(t + dt)
        rx, ry = root.position
        root.velocity = (nx - rx) * rate, (ny - ry) * rate
        root.angular_velocity = (na - root.angle) * rate
        space.step(dt)
    error = max(0, 0.018 - tx) + max(0, abs(ty) - GAP)
    success = bool(tx >= 0.018 and abs(ty) <= GAP and not bypass)
    result = np.array([success, tx, ty, bypass, error])
    if not np.isfinite(result).all() or abs(tx) > 0.3 or abs(ty) > 0.3:
        raise RuntimeError(f"Invalid sheet trajectory {props} {cmd} {seed}")
    return result, np.asarray(frames)


def camera(nodes):
    im = Image.new("RGB", (96, 80), (236, 233, 224))
    draw = ImageDraw.Draw(im)

    def pt(row):
        return (8 + (row[0] + 0.155) * 565, 25 - row[1] * 565)

    draw.line([pt(p) for p in nodes], fill=(47, 103, 117), width=2)
    x, y = pt(nodes[0])
    draw.rectangle((x - 3, y - 3, x + 2, y + 3), fill=(181, 83, 49))
    x, y = pt(nodes[-1])
    draw.ellipse((x - 1.4, y - 1.4, x + 1.4, y + 1.4), fill=(65, 139, 75))
    return np.asarray(im.resize((48, 40), Image.Resampling.BOX))
