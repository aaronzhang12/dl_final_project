"""Can a patient probe-free visual controller use the same machine inlet?"""

import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sheet import BANK, D, execute


def trial(row):
    p, cmd, seed = row
    return execute(p, cmd, seed, feedback="slow")[0]


def simulate(work):
    with ProcessPoolExecutor(max_workers=6) as pool:
        return np.array(list(pool.map(trial, work)))


def run():
    src = np.load(BANK / "source.npz")
    ev = np.load(BANK / "library.npz")
    commands = np.array(
        [[0, angle, gain] for angle in (0, 0.20, 0.40, 0.60) for gain in (1.8, 3.6)]
    )
    p = src["props"][:36]
    g = src["ids"][:36] // 4
    v = simulate(
        [(row, cmd, 7801 + 3 * grp) for row, grp in zip(p, g) for cmd in commands]
    ).reshape(len(p), len(commands), 5)
    # Maximize source success, break ties by distance to the opening.
    q = (v[..., 0] - 0.15 * np.clip(v[..., 4] / 0.045, 0, 1)).mean(0)
    idx = q.argmax()
    cmd = commands[idx]
    p = ev["props"]
    g = ev["groups"]
    v = simulate([(row, cmd, 7801 + 3 * grp + 2) for row, grp in zip(p, g)])
    mid = np.isin(np.arange(len(p)) % 8, [2, 3, 4, 5])
    out = {
        "duration_s": 4.2,
        "chosen_angle_rad": cmd[1],
        "chosen_gain_per_s": cmd[2],
        "new_all": v[:, 0].mean(),
        "new_middle": v[mid, 0].mean(),
        "source_range": v[~mid, 0].mean(),
        "bypass": v[:, 3].mean(),
    }
    out["candidate_source_quality"] = q.tolist()
    (D / "slow.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
