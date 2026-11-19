"""Locked split, independent reset streams, and common task starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from collect import run, p  # noqa: E402

run_root = os.environ.get("PUSH_ZERO_RUN")
ART = Path(run_root).resolve() if run_root else HERE
DATA = ART / "cache" if run_root else HERE.parent / "data" / "zero-shot-v1"


def frozen_file(name):
    """Prefer this run's manifest; a clean evaluation can use published selections."""
    local = ART / name
    return local if local.exists() else HERE / name


SPLITS = {"train": (10000, 10200), "validation": (10200, 10250), "test": (10250, 10350)}
FAMILIES = {0: "box", 1: "cylinder", 3: "triangle", 4: "chamfered"}
ACTIONS = list(product((-0.017, -0.006, 0.006, 0.017), (0.108, 0.132), (0.34, 0.54)))
GOALS = np.array(
    [(x, side * 20, side * np.deg2rad(30)) for x in (90, 125) for side in (-1, 1)]
)
STREAMS = {"nudge": 1, "pulse": 2, "task": 3}
RATE = 360


def groups(split):
    return [g for g in range(*SPLITS[split]) if g % 5 in FAMILIES]


def objects(group):
    rng = np.random.default_rng(94000 + group)
    x, y, h = rng.uniform([0.025, 0.025, 0.022], [0.044, 0.040, 0.049])
    shift = rng.uniform(0.25, 0.48) * min(y, h)
    multiplier = rng.uniform(0.86, 1.14)
    return [
        (group % 5, x, y, h, sign * shift, mu * multiplier)
        for mu in (0.16, 0.65)
        for sign in (1, -1)
    ]


def reset_seed(group, repeat, stream):
    # Disjoint namespaces; no variant or action index, for paired physical comparisons.
    return 10_000_000 + group * 16 + repeat * 4 + STREAMS[stream]


def collect_group(args):
    group, split = args
    folder = DATA / split
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{group}.npz"
    if file.exists():
        return
    clips = []
    views = []
    poses = []
    for obj in objects(group):
        for repeat in (0, 1):
            clips.append(
                [
                    run(obj, reset_seed(group, repeat, kind), kind, 0, rate=RATE)
                    for kind in ("nudge", "pulse")
                ]
            )
            seed = reset_seed(group, repeat, "task")
            views.append(run(obj, seed, "initial_view", 0, rate=RATE))
            if split != "test":
                poses.append([run(obj, seed, "parking", a, rate=RATE) for a in ACTIONS])
    payload = dict(clips=np.asarray(clips, dtype=np.uint8), views=np.asarray(views))
    if poses:
        payload["poses"] = np.asarray(poses)
    tmp = file.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(file)


def score(obj, poses):
    """All four targets. Output dimensions are [..., goal, action, metric]."""
    xy = np.linalg.norm(poses[..., None, :, :2] * 1000 - GOALS[:, None, :2], axis=-1)
    sym = 2 if obj[0] == 0 else 1
    yaw = (
        np.abs(
            np.angle(np.exp(1j * sym * (poses[..., None, :, 2] - GOALS[:, None, 2])))
        )
        / sym
    )
    if obj[0] == 1:
        yaw = np.zeros_like(yaw)
    return np.stack(
        [
            np.hypot(xy, 2000 * obj[1] * np.sin(yaw / 2)),
            xy,
            (xy <= 20) & (yaw <= np.deg2rad(20)),
        ],
        axis=-1,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=SPLITS)
    args = ap.parse_args()
    if args.split == "test" and not frozen_file("freeze.json").exists():
        ap.error("freeze validation selections before collecting test observations")
    ids = groups(args.split)
    with ProcessPoolExecutor(
        max_workers=6, initializer=p.connect, initargs=(p.DIRECT,)
    ) as pool:
        list(pool.map(collect_group, [(g, args.split) for g in ids]))
    print(args.split, len(ids), "exteriors", flush=True)
