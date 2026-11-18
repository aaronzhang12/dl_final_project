"""A passive guide on a moving belt. Evaluate lateral error at a fixed exit plane."""

from collect import p, np, OUT, body
from PIL import Image

ACTIONS = [(angle, side) for angle in (15, 30, 45, 60) for side in (-0.008, 0.008)]
GOALS = (0.040, 0.075)


def route(obj, seed, act, render=False, rate=240):
    kind, x, y, h, shift, friction = obj
    rng = np.random.default_rng(seed)
    p.resetSimulation()
    p.setTimeStep(1 / rate)
    p.setGravity(0, 0, -9.81)
    p.setPhysicsEngineParameter(numSolverIterations=40)
    belt = body(
        p.GEOM_BOX,
        dict(halfExtents=[1.4, 0.36, 0.01]),
        0,
        [0, 0, -0.01],
        [0.7, 0.7, 0.7, 1],
    )
    p.changeDynamics(belt, -1, lateralFriction=1)
    shape, dims = [
        (p.GEOM_BOX, dict(halfExtents=[x, y, h])),
        (p.GEOM_CYLINDER, dict(radius=y, height=2 * h)),
        (p.GEOM_SPHERE, dict(radius=h)),
    ][int(kind)]
    target = body(
        shape,
        dims,
        0.25,
        [-0.14, rng.uniform(-0.005, 0.005), h + 0.0001],
        [0.16, 0.34, 0.79, 1],
        shift,
    )
    pos, _ = p.getBasePositionAndOrientation(target)
    p.resetBasePositionAndOrientation(
        target, pos, p.getQuaternionFromEuler([0, 0, rng.uniform(-0.1, 0.1)])
    )
    p.changeDynamics(
        target,
        -1,
        lateralFriction=friction,
        rollingFriction=0.0003,
        linearDamping=0.002,
        angularDamping=0.002,
    )
    angle, offset = act
    theta = np.deg2rad(angle)
    center = [0.08 * np.cos(theta), offset - 0.023 + 0.08 * np.sin(theta), 0.048]
    guide = body(
        p.GEOM_BOX,
        dict(halfExtents=[0.08, 0.004, 0.048]),
        0,
        center,
        [0.9, 0.36, 0.14, 1],
    )
    p.resetBasePositionAndOrientation(
        guide, center, p.getQuaternionFromEuler([0, 0, theta])
    )
    for _ in range(round(0.15 * rate)):
        p.stepSimulation()
    view = p.computeViewMatrix([0.03, -0.16, 0.73], [0.03, 0.035, 0], [0, 1, 0])
    proj = p.computeProjectionMatrixFOV(38, 1.5, 0.01, 2)
    frames = []
    speed = rng.uniform(0.285, 0.315)
    last = None
    for i in range(3 * rate):
        if render and i % round(rate * 0.12) == 0:
            frames.append(
                np.array(
                    p.getCameraImage(192, 128, view, proj, renderer=p.ER_TINY_RENDERER)[
                        2
                    ]
                ).reshape(128, 192, 4)[:, :, :3]
            )
        p.resetBaseVelocity(belt, [speed, 0, 0])
        p.stepSimulation()
        com, q = p.getBasePositionAndOrientation(target)
        cur = np.array(p.multiplyTransforms(com, q, [0, -shift, 0], [0, 0, 0, 1])[0])
        if cur[0] >= 0.20:
            frac = (0.20 - last[0]) / (cur[0] - last[0])
            return [1, last[1] + frac * (cur[1] - last[1]), i / rate], frames
        last = cur
    return [0, last[1], 3.0], frames


def main():
    p.connect(p.DIRECT)
    for name in ("runs", "confirmation"):
        objects = np.load(OUT / (name + ".npz"))["objects"]
        rows = []
        gallery = Image.new("RGB", (192 * 5, 128 * 3))
        for j, obj in enumerate(objects):
            repeats = []
            for rep in range(2):
                outcomes = []
                for ai, action in enumerate(ACTIONS):
                    show = j in (0, 4, 8) and rep == 0 and ai == 4
                    v, frames = route(
                        obj,
                        10000 + j * 5 + rep + (0 if name == "runs" else 3000),
                        action,
                        show,
                    )
                    outcomes.append(v)
                    if show:
                        for k, t in enumerate(
                            np.linspace(0, len(frames) - 1, 5).astype(int)
                        ):
                            gallery.paste(
                                Image.fromarray(frames[t]), (192 * k, 128 * (j // 4))
                            )
                repeats.append(outcomes)
            rows.append(repeats)
        np.save(OUT / (name + "-conveyor.npy"), rows)
        gallery.save(OUT / (name + "-conveyor.png"))
        print(name, flush=True)


if __name__ == "__main__":
    main()
