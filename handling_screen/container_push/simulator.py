"""Planar scan-based pushing, with independent exterior and interior contact laws."""

from functools import lru_cache
from itertools import product
import json
import math

import numpy as np
import pymunk as pm
from PIL import Image, ImageDraw

from assets import BANK, D

SHAPES = json.loads((D / "shapes.json").read_text())
CONTENTS = ("empty", "bonded", "slick disk", "grippy disk", "slick bar", "grippy bar")
GOALS = np.array(
    list(product((0.080, 0.125), (-0.02, 0, 0.02), np.deg2rad((-25, 0, 25))))
)
rng = np.random.default_rng(9914)
q = np.column_stack([(rng.permutation(24) + rng.random(24)) / 24 for _ in range(4)])
ACTIONS = np.array([-0.66, -0.35, 0.078, 0.19]) + q * [1.32, 0.70, 0.080, 0.43]
NUDGE = (0.49, -0.10, 0.047, 0.16)
JOG = (0, 0, 0, 0.40)
TIP = 0.008
BG = (236, 232, 221)


def build(scan, variant):
    r = np.random.default_rng(12541 + 103 * scan + variant)
    scale, mass, ratio, low, high, slip, grip = r.uniform(
        [0.89, 0.11, 0.55, 0.17, 0.48, 0.025, 0.39],
        [1.11, 0.31, 1.05, 0.25, 0.66, 0.08, 0.65],
    )
    hull = np.array(SHAPES[scan]["hull"]) * scale
    # Largest conservative centered circle in the contact hull accommodates a carrier.
    edge = np.roll(hull, -1, axis=0) - hull
    radius = np.min(np.abs(np.cross(edge, hull)) / np.linalg.norm(edge, axis=1))
    return scan, scale, hull, radius, mass, mass * ratio, (low, high), (slip, grip)


def pivot(space, a, b, local_a, local_b, force):
    joint = pm.PivotJoint(a, b, local_a, local_b)
    joint.max_bias = 0
    joint.max_force = force
    space.add(joint)
    return joint


def pose(body):
    return [body.position.x, body.position.y, body.angle]


def execute(
    spec,
    table,
    supports,
    content,
    cmd,
    seed,
    *,
    jog=False,
    capture=False,
    rate=240,
    contact=None,
    tap=False,
    diagnostic=None,
    pad_map=None
):
    scan, scale, hull, radius, shell_mass, load, floor_mu, lining = spec
    r = np.random.default_rng(seed)
    yaw, dx, dy, ux, uy, phi = r.uniform(-1, 1, 6)
    yaw *= 0.055
    start = pm.Vec2d(dx * 0.0015, dy * 0.0015)
    space = pm.Space()
    space.iterations = 18
    space.collision_slop = 0.00006
    floor = pm.Body(body_type=pm.Body.KINEMATIC)
    space.add(floor)
    bonded = content == 1
    shell_i = pm.moment_for_poly(shell_mass, hull.tolist())
    ring = radius * ((0.28 if supports == 0 else 0.90) if contact is None else 0.65)
    disk_radius = 0.22 * radius
    shell = pm.Body(
        shell_mass + load * bonded,
        shell_i + bonded * pm.moment_for_circle(load, 0, disk_radius),
    )
    shell.position, shell.angle = start, yaw
    outer = pm.Poly(shell, hull.tolist(), radius=0.0003)
    outer.filter = pm.ShapeFilter(categories=1, mask=2)
    outer.friction = 0.58
    space.add(shell, outer)
    total_weight = (shell_mass + load * (content != 0)) * 9.81
    for i, (ax, ay) in enumerate([(ring, 0), (-ring, 0), (0, ring), (0, -ring)]):
        mu = floor_mu[table] if pad_map is None else pad_map[i]
        pivot(space, floor, shell, (0, 0), (ax, ay), total_weight * mu / 4)
    payload = None
    internal = None
    half_x, half_y = 0.71 * radius, 0.59 * radius
    if content >= 2:
        points = [
            (half_x, half_y),
            (-half_x, half_y),
            (-half_x, -half_y),
            (half_x, -half_y),
        ]
        for k, a in enumerate(points):
            wall = pm.Segment(shell, a, points[(k + 1) % 4], 0.0007)
            wall.filter = pm.ShapeFilter(categories=4, mask=8)
            wall.friction, wall.elasticity = 0.40, 0.50
            space.add(wall)
        disk = (content < 4) if contact is None else (content != 3)
        size = (0.54 * radius, 0.23 * radius)
        inertia = (
            pm.moment_for_circle(load, 0, disk_radius)
            if disk
            else pm.moment_for_box(load, size)
        )
        payload = pm.Body(load, inertia)
        payload.position = shell.local_to_world(
            (0.30 * half_x * ux, 0.30 * half_y * uy)
        )
        if contact is not None and content >= 4:
            payload.position = shell.local_to_world((0.001 * ux, 0.001 * uy))
        payload.angle = yaw + phi * 1.1
        piece = (
            pm.Circle(payload, disk_radius)
            if disk
            else pm.Poly.create_box(payload, size)
        )
        piece.filter = pm.ShapeFilter(categories=8, mask=4)
        piece.friction, piece.elasticity = 0.45, 0.40
        space.add(payload, piece)
        drag = load * 9.81 * lining[content % 2]
        internal = pivot(
            space, shell, payload, shell.world_to_local(payload.position), (0, 0), drag
        )
        spin = pm.SimpleMotor(shell, payload, 0)
        spin.max_force = drag * disk_radius * 0.55
        space.add(spin)
        if contact is not None and content >= 4:
            spring = (55.0, 360.0)[(content - 4) // 2]
            ratio = (0.10, 0.85)[content % 2]
            damp = (
                2 * ratio * math.sqrt(spring * load * shell_mass / (load + shell_mass))
            )
            space.add(pm.DampedSpring(shell, payload, (0, 0), (0, 0), 0, spring, damp))

    offset, angle, length, duration = cmd
    y = offset * min(hull[:, 1].max(), -hull[:, 1].min())
    # First intersection along the physical approach line, expanded by tip clearance.
    along = np.array([math.cos(angle), math.sin(angle)])
    boundary = pm.Body(body_type=pm.Body.STATIC)
    temp = pm.Poly(boundary, hull.tolist(), radius=0.0003)
    temp.cache_bb()
    aim = np.array([0.0, y])
    hit = temp.segment_query(tuple(aim - along * 0.4), tuple(aim), TIP)
    if hit is None:
        raise ValueError("No accessible rear contact")
    origin = shell.local_to_world(
        tuple(aim - 0.4 * (1 - hit.alpha) * along - 0.002 * along)
    )
    direction = pm.Vec2d(*along).rotated(yaw)
    finger = pm.Body(body_type=pm.Body.KINEMATIC)
    if tap:
        finger = pm.Body(0.115, pm.moment_for_circle(0.115, 0, TIP))
        finger.velocity = direction * 0.60
    finger.position = origin
    pad = pm.Circle(finger, TIP)
    pad.friction = 0.65
    pad.filter = pm.ShapeFilter(categories=2, mask=1 if contact is None else 0)
    if not jog:
        space.add(finger, pad)

    settle = 0.74
    steps = round((duration + settle) * rate)
    samples = set(np.rint(np.linspace(0, steps, 21)).astype(int)) if capture else set()
    frame = []
    active = True
    max_indent = 0.0
    peak_cavity_escape = 0.0
    for k, v in enumerate(speeds(duration, length, steps, rate, jog)):
        if k in samples:
            frame.append(
                pose(shell)
                + (
                    [finger.position.x, finger.position.y]
                    if active and not jog
                    else [np.nan] * 2
                )
                + (pose(payload) if payload else [np.nan] * 3)
                + [floor.position.x, floor.position.y]
            )
        if k == steps:
            break
        if jog:
            floor.velocity = (0.75 * v, -0.66 * v)
        elif k >= round((0.12 if tap else duration) * rate):
            if active:
                space.remove(pad, finger)
                active = False
        elif not tap:
            finger.velocity = direction * v
        if contact is not None and active and not jog:
            query = outer.point_query(finger.position)
            depth = TIP - query.distance
            if depth > 0:
                max_indent = max(max_indent, depth)
                outward = query.gradient
                tangent = outward.perpendicular()
                relative = finger.velocity - shell.velocity_at_world_point(query.point)
                normal_force = max(
                    0.0,
                    contact * depth
                    - 0.62 * math.sqrt(contact * shell.mass) * relative.dot(outward),
                )
                shear = max(
                    -0.38 * normal_force,
                    min(0.38 * normal_force, 12 * relative.dot(tangent)),
                )
                force = outward * float(-normal_force) + tangent * float(shear)
                shell.apply_force_at_world_point(force, query.point)
                if tap:
                    finger.apply_force_at_world_point(-force, finger.position)
        if internal is not None and k % 4 == 0:
            internal.anchor_a = shell.world_to_local(payload.position)
        space.step(1 / rate)
        if diagnostic is not None and payload is not None:
            loc = shell.world_to_local(payload.position)
            peak_cavity_escape = max(
                peak_cavity_escape, abs(loc.x) - half_x, abs(loc.y) - half_y
            )
    if diagnostic is not None:
        diagnostic.update(
            max_indentation_mm=max_indent * 1000,
            max_center_escape_mm=peak_cavity_escape * 1000,
            terminal_speed_mm_s=shell.velocity.length * 1000,
            terminal_yaw_rate=shell.angular_velocity,
        )
    disp = shell.position - start
    final = [disp.x, disp.y, shell.angle - yaw]
    if max(abs(disp.x), abs(disp.y)) > 0.9 or not np.isfinite(final).all():
        raise ValueError((scan, cmd, seed, final))
    return final, np.array(frame)


@lru_cache(maxsize=256)
def speeds(duration, length, steps, rate, jog):
    t = np.arange(steps + 2) / rate
    u = np.minimum(t / duration, 1)
    if jog:
        dis = 0.045 * np.sin(np.pi * u) ** 2
    else:
        dis = length * (1 - np.cos(np.pi * u)) * 0.5
    return np.diff(dis) * rate


@lru_cache(maxsize=200)
def sprite(scan, side):
    return (
        Image.open(BANK / (SHAPES[scan]["name"] + ".png"))
        .convert("RGBA")
        .resize((side, side), Image.Resampling.LANCZOS)
    )


def render(
    spec, state, *, size=64, span=0.34, center=(0.025, 0), cutaway=False, goal=None
):
    scan, scale, hull, radius = spec[:4]
    k = size / span

    def xy(x, y):
        return ((x - center[0]) * k + size / 2, (center[1] - y) * k + size / 2)

    im = Image.new("RGB", (size, size), BG)
    d = ImageDraw.Draw(im)
    x, y, ang, fx, fy, px, py, pang, tx, ty = state
    # Sparse support-board grid makes tray motion visible without command telemetry.
    for u in np.arange(-0.5, 0.5, 0.04):
        xx, yy = xy(u + tx, u + ty)
        d.line([(xx, 0), (xx, size)], fill=(218, 214, 205))
        d.line([(0, yy), (size, yy)], fill=(218, 214, 205))
    art = sprite(scan, max(4, round(k * SHAPES[scan]["sprite_span_m"] * scale)))
    rot = art.rotate(np.rad2deg(ang), resample=Image.Resampling.BILINEAR, expand=True)
    cx, cy = xy(x, y)
    im.paste(rot, (round(cx - rot.width / 2), round(cy - rot.height / 2)), rot)

    def dot(x, y, rad, color):
        sx, sy = xy(x, y)
        d.ellipse((sx - rad, sy - rad, sx + rad, sy + rad), fill=color)

    dot(
        x + radius * 0.46 * math.cos(ang),
        y + radius * 0.46 * math.sin(ang),
        max(1, k * 0.0025),
        "#f5c864",
    )
    if np.isfinite(fx):
        dot(fx, fy, k * TIP, "#b85232")
    if cutaway and np.isfinite(px):
        dot(px, py, k * radius * 0.22, "#be4d8a")
    if goal is not None:
        gx, gy, ga = goal
        sx, sy = xy(gx, gy)
        d.ellipse((sx - 4, sy - 4, sx + 4, sy + 4), outline="#844568", width=2)
        d.line(
            [(sx, sy), xy(gx + 0.02 * math.cos(ga), gy + 0.02 * math.sin(ga))],
            fill="#844568",
            width=2,
        )
    return im
