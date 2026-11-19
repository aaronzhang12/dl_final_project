"""Fixed table and lining coefficients, three fresh scanned objects, independently reset probes."""

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np

from assets import BANK, NAMES, EXTRA
from simulator import build, execute, render, NUDGE, JOG, ACTIONS


def fixed_spec(scan, variant):
    spec = list(build(scan, variant))
    spec[-2:] = [(0.36, 0.36), (0.16, 0.16)]
    r = np.random.default_rng(109145 + 223 * scan + variant)
    return tuple(spec), r.uniform([550, 3100], [850, 4500])


def fixed_jobs():
    return [
        (s, v)
        for s in range(len(NAMES) + len(EXTRA))
        for v in ((31, 32, 33) if s >= len(NAMES) else (14, 15, 16))
    ]


def collect(pair):
    scan, v = pair
    out = BANK / f"fixed-{scan}-{v}.npz"
    if out.exists():
        return out.name
    spec, k = fixed_spec(scan, v)
    imgs, pos = [], []
    for stiffness, content in product(range(2), range(8)):
        state = scan * 1000 + v * 10
        clips = []
        for j, cmd in enumerate((NUDGE, JOG, NUDGE)):
            _, frames = execute(
                spec,
                0,
                0,
                content,
                cmd,
                61400 + state + j,
                jog=j == 1,
                tap=j == 2,
                capture=True,
                contact=k[stiffness],
                rate=480,
            )
            clips.append([np.array(render(spec, frame)) for frame in frames])
        imgs.append(clips)
        pos.append(
            [
                [
                    execute(
                        spec,
                        0,
                        0,
                        content,
                        cmd,
                        115201 + state + r,
                        contact=k[stiffness],
                        rate=480,
                    )[0]
                    for cmd in ACTIONS
                ]
                for r in range(2)
            ]
        )
    tmp = out.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(tmp, clips=np.uint8(imgs), poses=pos)
    tmp.replace(out)
    return out.name


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=5) as ex:
        for name in ex.map(collect, fixed_jobs()):
            print(name, flush=True)
