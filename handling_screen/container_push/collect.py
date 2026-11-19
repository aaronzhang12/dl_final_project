"""One resumable shard per independent exterior build."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
import time

import numpy as np
from assets import BANK, HOLDOUT, NAMES
from simulator import ACTIONS, JOG, NUDGE, build, execute, render


def jobs():
    return [
        (s, v)
        for s in range(len(NAMES))
        for v in ((8, 9) if s in HOLDOUT else (0, 1, 2, 8, 9))
    ]


def collect(pair):
    scan, variant = pair
    name = BANK / f"build-{scan}-{variant}.npz"
    if name.exists():
        return name.name
    spec = build(scan, variant)
    clips, outcomes = [], []
    for table, supports, content in product(range(2), range(2), range(6)):
        group_seed = scan * 1000 + variant * 10
        video = []
        for j, cmd in enumerate([NUDGE, JOG]):
            _, frames = execute(
                spec,
                table,
                supports,
                content,
                cmd,
                51000 + group_seed + j,
                jog=(j == 1),
                capture=True,
            )
            video.append([np.array(render(spec, s)) for s in frames])
        clips.append(video)
        outcomes.append(
            [
                [
                    execute(
                        spec, table, supports, content, cmd, 93000 + group_seed + repeat
                    )[0]
                    for cmd in ACTIONS
                ]
                for repeat in range(2)
            ]
        )
    tmp = name.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(tmp, clips=np.uint8(clips), poses=np.array(outcomes))
    tmp.replace(name)
    return name.name


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    t = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for name in workers.map(collect, jobs()):
            print(name, round(time.monotonic() - t, 1), flush=True)
