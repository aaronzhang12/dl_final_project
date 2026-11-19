"""Fresh physical builds, perturbations, and continuous commands for transfer evaluation."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from bench import BANK, SHAPES, PROBES, setup, run, render

ACTIONS = np.random.default_rng(29113).uniform(
    [-0.57, -0.32, 0.065, 0.16], [0.57, 0.32, 0.145, 0.48], (48, 4)
)


def collect(i):
    path = BANK / f"fresh-{i:02}.npz"
    if path.exists():
        return
    videos = []
    poses = []
    spans = []
    for j in range(40, 48):
        setting = setup(i, j)
        spec = setting[0]
        span = max(0.32, SHAPES[i]["sprite_span_m"] * spec[1] + 0.135)
        clips = []
        for h, cmd in enumerate(PROBES):
            _, frames = run(setting, cmd, 131402 + 100 * i + 3 * j + h, capture=True)
            clips.append(
                [np.asarray(render(spec, s, size=64, span=span)) for s in frames]
            )
        videos.append(clips)
        spans.append(span)
        poses.append(
            [
                [run(setting, cmd, 241331 + 100 * i + 2 * j + r)[0] for cmd in ACTIONS]
                for r in (0, 1)
            ]
        )
    np.savez_compressed(path, poses=poses, clips=np.uint8(videos), spans=spans)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as ex:
        list(ex.map(collect, range(len(SHAPES))))
