"""Vectorized planar dynamics, SI units. The camera never sees the undercarriage."""

from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
RATE = 600
LIP, GAP, RAIL = 0.095, 0.107, 0.006
TIP = 0.009
GOALS = np.array(
    [
        [x, y, np.deg2rad(a)]
        for x in (0.125, 0.155)
        for y in (-0.015, 0.015)
        for a in (-12, 0, 12)
    ]
)
PROBES = np.array([[-0.52, 0.23, 0.048, 0.20], [0.52, -0.23, 0.055, 0.34]])


# Body half-length, half-width, shell mass, fixed shell COM, load fraction,
# sliding coefficient, caster lateral and rolling resistance, trail, exterior friction.
def objects(groups):
    rows = []
    for g in groups:
        rng = np.random.default_rng(10332 + g)
        a, b, m, f, off, trail, base = rng.uniform(
            [0.044, 0.035, 0.64, 0.20, 0.20, 0.010, 0.16],
            [0.060, 0.050, 1.25, 0.53, 0.41, 0.018, 0.34],
        )
        low, high = rng.uniform(0.035, 0.13), rng.uniform(0.37, 0.65)
        for material in range(2):
            mu = [low, high][material]
            for sign in (-1, 1):
                rows.append(
                    [
                        a,
                        b,
                        m,
                        sign * off * b,
                        f,
                        mu,
                        0.14 + 1.15 * mu,
                        0.026 + 0.20 * mu,
                        trail,
                        base,
                    ]
                )
    return np.asarray(rows)


def actions(seed, n):
    # Stratify each continuous coordinate independently.
    rng = np.random.default_rng(seed)
    q = np.column_stack([(rng.permutation(n) + rng.random(n)) / n for _ in range(4)])
    return np.array([-0.78, -0.40, 0.115, 0.18]) + q * np.array(
        [1.56, 0.80, 0.075, 0.39]
    )


def cross(x, y, u, v):
    return x * v - y * u


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def simulate(
    kind,
    props,
    commands,
    seeds,
    *,
    probe=False,
    rate=RATE,
    capture=False,
    feedback_x=None,
    turn=None,
    handle=None,
):
    a, b, m, com, f, mu, lateral, rolling, trail, base = props.T
    offset, ang, length, speed = commands.T
    n = len(a)
    # Equal seeds give equal initial state for all actions and matched twins.
    randoms = np.array([np.random.default_rng(int(s)).uniform(-1, 1, 7) for s in seeds])
    yaw = 0.035 * randoms[:, 0]
    x, y = -np.sin(yaw) * com, np.cos(yaw) * com
    vx, vy, w = np.zeros((3, n))
    inertia = m * ((a * a + b * b) / 3 + com * com)
    h = 1 / rate
    end = length / speed
    fx0, fy0 = -a - TIP - 0.002, b * offset
    # Aim the approach at the specified accessible rear-face coordinate.
    fy0 -= (TIP + 0.002) * np.tan(ang)
    ca, sa = np.cos(yaw), np.sin(yaw)
    finger_x, finger_y = ca * fx0 - sa * fy0, sa * fx0 + ca * fy0
    dx, dy = np.cos(yaw + ang), np.sin(yaw + ang)
    ax = a[:, None] * np.array([-0.71, -0.71, 0.71, 0.71])
    ay = b[:, None] * np.array([-0.68, 0.68, -0.68, 0.68]) - com[:, None]
    caster = yaw[:, None] + randoms[:, 1:5] * np.pi
    normal_share = (1 + np.sign(ay) * com[:, None] / b[:, None]) * 0.25
    payload_mass = m * f / (1 - f)
    payload_r = 0.014
    # Start payload inside the cavity. Shell COM differs from its geometric center.
    lx, ly = (
        randoms[:, 5] * (a - payload_r - 0.005) * 0.80,
        randoms[:, 6] * (b - payload_r - 0.005) * 0.80,
    )
    px, py = ca * lx - sa * ly, sa * lx + ca * ly
    pvx, pvy = np.zeros((2, n))
    touched, engaged = np.zeros((2, n), dtype=bool)
    times = np.linspace(0, 0.69 if probe else 1.60, 16 if probe else 49)
    frame_steps = set(np.rint(times * rate).astype(int))
    frames = []
    brake = np.full(n, np.inf)

    def contact(dist, closing, stiffness, damp):
        return np.where(dist > 0, np.maximum(0, stiffness * dist + damp * closing), 0)

    if handle is not None:
        goal, steer, duration, closed = handle
        hx0, hy0 = -a * ca, -a * sa
        hx3, hy3 = (
            goal[:, 0] - a * np.cos(goal[:, 2]),
            goal[:, 1] - a * np.sin(goal[:, 2]),
        )
        reach = np.hypot(hx3 - hx0, hy3 - hy0) / 3
        hx1, hy1 = hx0 + reach * np.cos(yaw + steer), hy0 + reach * np.sin(yaw + steer)
        hx2, hy2 = hx3 - reach * np.cos(goal[:, 2]), hy3 - reach * np.sin(goal[:, 2])
        correction = np.zeros(n)
        previous_yaw = yaw.copy()
        last_yaw = yaw.copy()
    for k in range(round(times[-1] * rate) + 1):
        t = k * h
        c, s = np.cos(yaw), np.sin(yaw)
        gx, gy = x + s * com, y - c * com
        u = np.minimum(1, t / end)
        travel = length * (1 - np.cos(np.pi * u)) * 0.5
        v = np.pi * 0.5 * speed * np.sin(np.pi * u)
        if feedback_x is not None and k % round(rate / 30) == 0:
            brake = np.where(
                (gx + 0.12 * (vx + w * c * com) >= feedback_x) & np.isinf(brake),
                travel,
                brake,
            )
        v = np.where(travel < brake, v, 0)
        travel = np.minimum(travel, brake)
        tx, ty = finger_x + dx * travel, finger_y + dy * travel
        dirx, diry = dx, dy
        if turn is not None:
            curvature = turn / length
            heading = curvature * travel
            along, across = (
                np.sin(heading) / curvature,
                (1 - np.cos(heading)) / curvature,
            )
            tx, ty = (
                finger_x + dx * along - dy * across,
                finger_y + dy * along + dx * across,
            )
            dirx, diry = (
                dx * np.cos(heading) - dy * np.sin(heading),
                dy * np.cos(heading) + dx * np.sin(heading),
            )
        if handle is not None:
            time_fraction = np.minimum(1, t / duration)
            u = 0.5 * (1 - np.cos(np.pi * time_fraction))
            udot = 0.5 * np.pi * np.sin(np.pi * time_fraction) / duration
            z = 1 - u
            if k % round(rate / 30) == 0:
                previous_yaw, last_yaw = last_yaw, yaw.copy()
                sensed_rate = wrap(last_yaw - previous_yaw) * 30
                desired = wrap(goal[:, 2] * u + np.arctan2(sa, ca) * z)
                correction = closed * np.clip(
                    0.09 * wrap(last_yaw - desired) + 0.014 * sensed_rate, -0.035, 0.035
                )

            def bezier(p0, p1, p2, p3):
                pos = z**3 * p0 + 3 * z * z * u * p1 + 3 * z * u * u * p2 + u**3 * p3
                vel = (
                    3
                    * udot
                    * (z * z * (p1 - p0) + 2 * z * u * (p2 - p1) + u * u * (p3 - p2))
                )
                return pos, vel

            tx, hvx = bezier(hx0, hx1, hx2, hx3)
            ty, hvy = bezier(hy0, hy1, hy2, hy3)
            tx -= np.sin(goal[:, 2]) * correction
            ty += np.cos(goal[:, 2]) * correction
        if capture and k in frame_steps:
            frames.append(
                np.column_stack([gx, gy, yaw, tx, ty, px, py, caster, touched])
            )
        # Tip is an external moving circle. Resolve contact against the oriented shell.
        rx, ry = tx - gx, ty - gy
        qx, qy = c * rx + s * ry, -s * rx + c * ry
        ex, ey = qx - np.clip(qx, -a, a), qy - np.clip(qy, -b, b)
        norm = np.maximum(np.hypot(ex, ey), 1e-9)
        nx, ny = -(c * ex - s * ey) / norm, -(s * ex + c * ey) / norm
        # At zero distance use the nearest face (rare after penetration).
        inside = norm <= 1e-9
        if inside.any():
            nx0 = np.where(a - abs(qx) < b - abs(qy), -np.sign(qx), 0)
            ny0 = np.where(a - abs(qx) >= b - abs(qy), -np.sign(qy), 0)
            nx = np.where(inside, c * nx0 - s * ny0, nx)
            ny = np.where(inside, s * nx0 + c * ny0, ny)
        rx, ry = tx + TIP * nx - x, ty + TIP * ny - y
        dvx, dvy = dirx * v - vx + w * ry, diry * v - vy - w * rx
        fn = contact(TIP - norm, dvx * nx + dvy * ny, 4200, 26)
        ft = np.clip(12 * (-dvx * ny + dvy * nx), -0.50 * fn, 0.50 * fn)
        fx, fy = nx * fn - ny * ft, ny * fn + nx * ft
        torque = cross(rx, ry, fx, fy)
        if handle is not None:
            # A compliant point grip at the rear bar. It transmits force in both
            # directions and has no independent torsional actuator.
            rx, ry = -c * a + s * com, -s * a - c * com
            fx = 580 * (tx - x - rx) + 26 * (hvx - vx + w * ry)
            fy = 580 * (ty - y - ry) + 26 * (hvy - vy - w * rx)
            limit = np.minimum(1, 7 / np.maximum(1e-8, np.hypot(fx, fy))) * (t < 1.30)
            fx *= limit
            fy *= limit
            torque = cross(rx, ry, fx, fy)
        engaged |= fn > 0.02 if handle is None else t < 1.30
        # Two semi-infinite rails. Use shell corners on the sides and a rounded
        # nose on each rail to capture collisions at the entrance.
        if not probe:
            for side in (-1, 1):
                rx0, ry0 = LIP - gx, side * (GAP + RAIL) - gy
                ux, uy = c * rx0 + s * ry0, -s * rx0 + c * ry0
                ox, oy = np.clip(ux, -a, a) - ux, np.clip(uy, -b, b) - uy
                d = np.maximum(np.hypot(ox, oy), 1e-9)
                nx, ny = (c * ox - s * oy) / d, (s * ox + c * oy) / d
                inside = (abs(ux) <= a) & (abs(uy) <= b)
                if inside.any():
                    near_x = (a - abs(ux)) < (b - abs(uy))
                    ox = np.where(near_x, -np.sign(ux), 0)
                    oy = np.where(near_x, 0, -np.sign(uy))
                    nx = np.where(inside, c * ox - s * oy, nx)
                    ny = np.where(inside, s * ox + c * oy, ny)
                    d = np.where(inside, -np.minimum(a - abs(ux), b - abs(uy)), d)
                rx, ry = rx0 + gx - x + RAIL * nx, ry0 + gy - y + RAIL * ny
                force = contact(
                    RAIL - d, -(vx - w * ry) * nx - (vy + w * rx) * ny, 4000, 25
                )
                fx += force * nx
                fy += force * ny
                torque += force * cross(rx, ry, nx, ny)
                touched |= d < RAIL
                # Evaluate every vertex in world coordinates. After a quarter
                # turn either local side can be the one touching this rail.
                for longitudinal, transverse in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    rx = c * (longitudinal * a) - s * (transverse * b - com)
                    ry = s * (longitudinal * a) + c * (transverse * b - com)
                    penetration = side * (y + ry) - GAP
                    active = x + rx >= LIP
                    force = active * contact(
                        penetration, side * (vy + w * rx), 4000, 25
                    )
                    fy -= side * force
                    torque -= rx * side * force
                    touched |= active & (penetration > 0)
        if kind == "cart":
            rx = c[:, None] * ax - s[:, None] * ay
            ry = s[:, None] * ax + c[:, None] * ay
            wx, wy = vx[:, None] - w[:, None] * ry, vy[:, None] + w[:, None] * rx
            cw, sw = np.cos(caster), np.sin(caster)
            forward, sideways = wx * cw + wy * sw, -wx * sw + wy * cw
            # Swivel lag model. The no-lateral-slip caster relation is
            # phi_dot = v_pivot_perp / trail. Partial swivel response allows scrub.
            phidot = 0.72 * sideways / trail[:, None]
            weight = 9.81 * m[:, None] * normal_share
            drag = -weight * rolling[:, None] * np.tanh(forward / 0.035)
            scrub = (
                -weight
                * lateral[:, None]
                * np.tanh((sideways - trail[:, None] * phidot) / 0.050)
            )
            wx, wy = cw * drag - sw * scrub, sw * drag + cw * scrub
            fx += wx.sum(1)
            fy += wy.sum(1)
            torque += cross(
                rx - trail[:, None] * cw, ry - trail[:, None] * sw, wx, wy
            ).sum(1)
            caster += h * phidot
        else:
            # Distributed shell/table friction, including the payload's normal load.
            rx = c[:, None] * ax - s[:, None] * ay
            ry = s[:, None] * ax + c[:, None] * ay
            ux, uy = vx[:, None] - w[:, None] * ry, vy[:, None] + w[:, None] * rx
            scale = (
                -base[:, None]
                * (m + payload_mass)[:, None]
                * 9.81
                * normal_share
                / np.maximum(0.020, np.hypot(ux, uy))
            )
            fx += (scale * ux).sum(1)
            fy += (scale * uy).sum(1)
            torque += (scale * cross(rx, ry, ux, uy)).sum(1)
            rx, ry = px - x, py - y
            ux, uy = pvx - vx + w * ry, pvy - vy - w * rx
            relx, rely = c * ux + s * uy, -s * ux + c * uy
            bx, by = c * (px - gx) + s * (py - gy), -s * (px - gx) + c * (py - gy)
            drag = -9.81 * payload_mass * mu / np.maximum(0.018, np.hypot(ux, uy))
            wallx = -np.sign(bx) * contact(
                abs(bx) - (a - payload_r - 0.003), np.sign(bx) * relx, 3600, 18
            )
            wally = -np.sign(by) * contact(
                abs(by) - (b - payload_r - 0.003), np.sign(by) * rely, 3600, 18
            )
            loadx, loady = (
                drag * ux + c * wallx - s * wally,
                drag * uy + s * wallx + c * wally,
            )
            fx -= loadx
            fy -= loady
            torque -= cross(rx, ry, loadx, loady)
            pvx += h * loadx / payload_mass
            pvy += h * loady / payload_mass
            px += h * pvx
            py += h * pvy
        vx += h * fx / m
        vy += h * fy / m
        w += h * torque / inertia
        x += h * vx
        y += h * vy
        yaw += h * w
    pose = np.column_stack([gx, gy, wrap(yaw), touched, engaged])
    assert np.isfinite(pose).all() and np.max(np.abs(pose[:, :2])) < 2
    return pose, np.array(frames)
