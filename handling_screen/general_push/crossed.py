"""Matched surface and loading interventions at identical visible geometry."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from bench import BANK, SHAPES, PROBES, setup, run, render
from transfer_bank import ACTIONS


def cases(i):
    spec, pts, _, _, mass, _ = setup(i, 40)
    for slope in ((0, 0), (0.95, -0.85)):
        weights = np.exp(((pts - pts.mean(0)) / (np.ptp(pts, axis=0) / 2)) @ slope)
        weights /= weights.sum()
        for mu in (0.22, 0.55):
            yield spec, pts, weights, weights @ pts, mass, mu


def collect(i):
    file = BANK / f"cross-{i:02}.npz"
    if file.exists():
        return
    spec = setup(i, 40)[0]
    span = max(0.32, SHAPES[i]["sprite_span_m"] * spec[1] + 0.135)
    videos = []
    poses = []
    for setting in cases(i):
        clips = []
        for h, cmd in enumerate(PROBES):
            _, frames = run(setting, cmd, 905123 + 100 * i + h, capture=True)
            clips.append(
                [np.asarray(render(spec, s, size=64, span=span)) for s in frames]
            )
        videos.append(clips)
        poses.append(
            [
                [run(setting, cmd, 791232 + 100 * i + r)[0] for cmd in ACTIONS]
                for r in (0, 1)
            ]
        )
    np.savez_compressed(
        file, poses=poses, clips=np.uint8(videos), spans=np.repeat(span, 4)
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as ex:
        list(ex.map(collect, range(len(SHAPES))))
