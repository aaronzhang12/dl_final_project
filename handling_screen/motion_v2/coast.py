"""Short reach, retracting fingertip; crossed friction and compliance within each exterior."""

from parking import D, run, p, np
from itertools import product

A = list(product((-0.016, 0, 0.016), (0.048, 0.070), (0.12, 0.20, 0.32)))


def obj(j):
    rng = np.random.default_rng(36600 + j // 4)
    x, y, h = rng.uniform([0.025, 0.025, 0.020], [0.045, 0.039, 0.043])
    shift = rng.uniform(-0.35, 0.35) * min(y, h)
    friction = (0.15 if (j % 4) // 2 == 0 else 0.67) * rng.uniform(0.65, 1.35)
    stiffness = (2200 if j % 2 == 0 else 35000) * rng.uniform(0.75, 1.25)
    damping = 2 * 0.55 * np.sqrt(0.25 * stiffness)
    return j // 4 % 5, x, y, h, shift, friction, stiffness, damping


def main():
    p.connect(p.DIRECT)
    clips = []
    raw = []
    objects = []
    for j in range(240):
        o = obj(j)
        objects.append(o)
        rate = 240 if j < 160 else 360
        clips.append([run(o, 34300 + j * 7, t, 0, rate) for t in ("nudge", "pulse")])
        raw.append(
            [
                [run(o, 50800 + (j // 4) * 7 + r, "coast", a, rate) for a in A]
                for r in (0, 1)
            ]
        )
        if j % 40 == 39:
            print(j + 1, flush=True)
    np.savez_compressed(D / "coast.npz", objects=objects, poses=raw, clips=clips)


if __name__ == "__main__":
    main()
