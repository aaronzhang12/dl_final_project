"""Physically continue from a standard first push, with a reachable second approach."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from bench import setup, run, render, BANK, SHAPES

FIRST = (0.0, 0, 0.065, 0.32)
MENU = list(product(range(4), (-0.48, 0, 0.48), (0.025, 0.055, 0.085)))


def collect(i):
    path = BANK / f"correct-{i:02}.npz"
    if path.exists():
        return path.name
    starts = []
    videos = []
    targets = []
    for j in range(24):
        case = setup(i, j)
        spec = case[0]
        span = max(0.32, SHAPES[i]["sprite_span_m"] * spec[1] + 0.135)
        clips = []
        poses = []
        out = []
        for r in (0, 1):
            start, frames = run(case, FIRST, 81122 + 500 * i + 2 * j + r, capture=True)
            poses.append(start)
            clips.append(
                [np.asarray(render(spec, s, size=64, span=span)) for s in frames]
            )
            out.append(
                [start]
                + [
                    run(
                        case,
                        (off, 0, dist, 0.28),
                        831923 + 151 * i + 2 * j + r,
                        side=side,
                        start=start,
                    )[0]
                    for side, off, dist in MENU
                ]
            )
        starts.append(poses)
        videos.append(clips)
        targets.append(out)
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, starts=starts, clips=np.uint8(videos), poses=targets)
    tmp.replace(path)
    return path.name


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as ex:
        for name in ex.map(collect, range(len(SHAPES))):
            print(name, flush=True)
