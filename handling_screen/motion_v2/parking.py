from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collect import run, p, np

D = Path(__file__).resolve().parent
A = list(product((-0.021, -0.010, 0, 0.010, 0.021), (0.095, 0.145), (0.25, 0.65)))


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    p.connect(p.DIRECT)
    clips = []
    poses = []
    objects = []
    actions = (
        list(product((-0.017, -0.006, 0.006, 0.017), (0.108, 0.132), (0.34, 0.54)))
        if args.transfer
        else A
    )
    for j in range(800, 920) if args.transfer else range(280):
        group = j // 4
        rng = np.random.default_rng(94000 + group)
        x, y, h = rng.uniform([0.025, 0.025, 0.022], [0.044, 0.04, 0.049])
        obj = (
            group % 5,
            x,
            y,
            h,
            (-1 if j % 2 else 1) * rng.uniform(0.25, 0.48) * min(y, h),
            (0.16 if j % 4 < 2 else 0.65) * rng.uniform(0.86, 1.14),
        )
        objects.append(obj)
        clips.append([run(obj, 19000 + 7 * j, t, 0) for t in ("nudge", "pulse")])
        poses.append(
            [
                [
                    run(
                        obj,
                        41000 + 7 * j + r,
                        "parking",
                        a,
                        rate=360 if args.transfer else 240,
                    )
                    for a in actions
                ]
                for r in range(2)
            ]
        )
        if j % 40 == 39:
            print(j + 1, flush=True)
    np.savez_compressed(
        D / ("parking-transfer.npz" if args.transfer else "parking.npz"),
        clips=clips,
        poses=poses,
        objects=objects,
    )


if __name__ == "__main__":
    main()
