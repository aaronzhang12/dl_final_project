"""Verify the planned disk actually starts clear, and audit timestep and rerouted rays."""

import json
import numpy as np
import pymunk as pm
from bench import BANK, D, PROBES, TIP, setup, run
from transfer_bank import ACTIONS
from outlines import register, boundary


def check():
    register()
    summary = {}
    for i in range(19, 27):
        saved = np.load(BANK / f"section-{i:02}.npz")["poses"]
        shifts = []
        gaps = []
        replay = []
        fine = []
        for jj in range(8):
            j = 40 + jj
            case = setup(i, j)
            bd = boundary(i, j)
            offsets = list(np.vstack([PROBES, ACTIONS])[:, 0])
            for h, cmd in enumerate(PROBES):
                offsets.append(
                    cmd[0]
                    + 0.013
                    * np.random.default_rng(131402 + 100 * i + 3 * j + h).uniform(-1, 1)
                )
            for repeat in (0, 1):
                jitter = 0.013 * np.random.default_rng(
                    241331 + 100 * i + 2 * j + repeat
                ).uniform(-1, 1)
                offsets.extend(ACTIONS[:, 0] + jitter)
            for off in offsets:
                hit, actual, intended = bd.ray(case[0][2], off)
                shifts.append(abs(actual - intended) * 1000)
                ini = hit.point + hit.normal * TIP - pm.Vec2d(0.002, 0)
                q = bd.space.point_query_nearest(ini, 1, pm.ShapeFilter())
                gaps.append((q.distance - TIP) * 1000)
            for a in (4, 13, 26, 45):
                seed = 241331 + 100 * i + 2 * j
                pose, _ = run(case, ACTIONS[a], seed, boundary=bd)
                high, _ = run(case, ACTIONS[a], seed, boundary=bd, rate=480)
                replay.append(np.max(np.abs(saved[jj, 0, a] - pose)))
                fine.append(
                    [
                        1000 * np.linalg.norm(pose[:2] - high[:2]),
                        abs(np.rad2deg(np.angle(np.exp(1j * (pose[2] - high[2]))))),
                    ]
                )
        summary[str(i)] = dict(
            n_lanes=len(shifts),
            replanned=int(np.count_nonzero(shifts)),
            max_lane_shift_mm=float(max(shifts)),
            min_initial_clearance_mm=float(min(gaps)),
            replay_max=float(max(replay)),
            rate_check_mean_mm_deg=np.mean(fine, 0).tolist(),
            rate_check_p90_mm_deg=np.percentile(fine, 90, axis=0).tolist(),
        )
    assert min(x["min_initial_clearance_mm"] for x in summary.values()) > -1e-5
    assert max(x["replay_max"] for x in summary.values()) < 1e-10
    (D / "section-checks.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    check()
