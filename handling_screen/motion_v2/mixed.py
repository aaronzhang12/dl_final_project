"""Continuous hidden dynamics. Give every object both reach-and-push and short-release actions."""

from parking import D, np, run, p
from itertools import product
import argparse


def menu(fresh):
    offsets = (-0.020, 0.0, 0.020) if not fresh else (-0.014, 0.007, 0.017)
    direct = list(
        product(
            ("parking",),
            offsets,
            (0.096, 0.140) if not fresh else (0.106, 0.128),
            (0.27, 0.61) if not fresh else (0.35, 0.50),
        )
    )
    release = list(
        product(
            ("coast",),
            offsets,
            (0.054, 0.070) if not fresh else (0.059, 0.066),
            (0.14, 0.27) if not fresh else (0.18, 0.235),
        )
    )
    return direct + release


def setting(j):
    geom = np.random.default_rng(874210 + j // 4)
    r = np.random.default_rng(294200 + j)
    x, y, h = geom.uniform([0.025, 0.026, 0.021], [0.046, 0.041, 0.048])
    mass = r.uniform(0.085, 0.58)
    k = np.exp(r.uniform(np.log(2500), np.log(38000)))
    return (
        j // 4 % 5,
        x,
        y,
        h,
        r.uniform(-0.49, 0.49) * min(y, h),
        r.uniform(0.105, 0.89),
        k,
        2 * r.uniform(0.30, 0.91) * np.sqrt(mass * k),
        mass,
        r.uniform(0.0003, 0.010),
        r.uniform(0.025, 0.62),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.confirm:
        args.fresh = True
    p.connect(p.DIRECT)
    out = []
    clips = []
    objs = []
    actions = menu(args.fresh)
    ids = (
        range(2000, 2100)
        if args.confirm
        else range(1000, 1160)
        if args.fresh
        else range(400)
    )
    for j in ids:
        o = setting(j)
        objs.append(o)
        rate = 360 if args.fresh else 240
        clips.append([run(o, 110011 + j * 9, t, 0, rate) for t in ("nudge", "pulse")])
        out.append(
            [
                [
                    run(o, 294723 + j * 9 + r, t, (offset, stroke, dur), rate)
                    for t, offset, stroke, dur in actions
                ]
                for r in (0, 1)
            ]
        )
        if j % 40 == 39:
            print(j + 1, flush=True)
    name = "mixed-confirm" if args.confirm else "mixed-fresh" if args.fresh else "mixed"
    np.savez_compressed(D / (name + ".npz"), clips=clips, poses=out, objects=objs)


if __name__ == "__main__":
    main()
