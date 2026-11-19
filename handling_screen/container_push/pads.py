"""Empty container control with four equal-load pads and equal mean friction."""

from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
from assets import BANK, NAMES, EXTRA, PAD_SCANS
from simulator import SHAPES, ACTIONS, NUDGE, JOG, build, execute, render

FIRST_NEW = len(NAMES) + len(EXTRA)


def jobs():
    return [
        (s, v)
        for s in range(FIRST_NEW + len(PAD_SCANS))
        for v in ((60, 61, 62, 63) if s >= FIRST_NEW else (40, 41, 42, 43, 60, 61))
    ]


def setup(scan, v, layout):
    spec = build(scan, v)
    r = np.random.default_rng(21203 + 713 * scan + v)
    amplitude = r.uniform(0.50, 0.82) if layout else 0.0
    angle = (
        (layout - 1) * np.pi / 4
        + r.uniform(-0.05, 0.05)
        + (np.pi / 8 if v >= 60 else 0)
    )
    dx, dy = amplitude * np.cos(angle), amplitude * np.sin(angle)
    mu = 0.36 * (1 + np.array([dx, -dx, dy, -dy]))
    assert np.isclose(mu.mean(), 0.36)
    span = max(0.34, SHAPES[scan]["sprite_span_m"] * spec[1] + 0.15)
    return spec, mu, np.array([dx, dy]), span


def collect(pair):
    scan, v = pair
    path = BANK / f"pads-{scan}-{v}.npz"
    if path.exists():
        return path.name
    video, out, traits = [], [], []
    for layout in range(9):
        spec, mu, traits_xy, span = setup(scan, v, layout)
        traits.append(traits_xy)
        seed = scan * 1000 + v * 10
        clips = []
        for j, cmd in enumerate((NUDGE, JOG)):
            _, frames = execute(
                spec,
                0,
                1,
                0,
                cmd,
                317200 + seed + j,
                jog=j == 1,
                capture=True,
                pad_map=mu,
            )
            clips.append([np.array(render(spec, state, span=span)) for state in frames])
        video.append(clips)
        out.append(
            [
                [
                    execute(spec, 0, 1, 0, cmd, 264000 + seed + r, pad_map=mu)[0]
                    for cmd in ACTIONS
                ]
                for r in range(2)
            ]
        )
    tmp = path.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(tmp, clips=np.uint8(video), poses=out, traits=traits)
    tmp.replace(path)
    return path.name


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as workers:
        for name in workers.map(collect, jobs()):
            print(name, flush=True)
