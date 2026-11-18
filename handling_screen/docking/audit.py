"""Fresh executions with and without identical feedback, and timestep controls."""

import argparse
import json
import numpy as np
from sim import simulate, GOALS, D, wrap
from collect import BANK


def metrics(p, g):
    xy = np.linalg.norm(p[:, :2] - g[:, :2], axis=1)
    ang = abs(wrap(p[:, 2] - g[:, 2]))
    return [
        float(np.mean(v))
        for v in [
            1000 * xy + 50 * ang + 40 * p[:, 3],
            (xy <= 0.020) & (ang <= np.deg2rad(15)) & (p[:, 3] == 0),
            xy * 1000,
            p[:, 3],
        ]
    ]


def audit(kind):
    bank = np.load(BANK / f"{kind}-transfer.npz")
    choices = np.load(BANK / f"{kind}-choices.npz")
    data = {}
    props = bank["props"]
    goals = np.tile(GOALS, (len(props), 1))
    for mode in ("static", "pooled", "ordered", "tracked"):
        ix = choices[f"{mode}-31"].ravel()
        seeds = np.repeat(bank["ids"] // 4 * 13 + 49002, len(GOALS))
        for brake in (False, True):
            poses, _ = simulate(
                kind,
                np.repeat(props, len(GOALS), axis=0),
                bank["actions"][ix],
                seeds,
                feedback_x=goals[:, 0] if brake else None,
            )
            data[f"{mode}-brake-{brake}"] = metrics(poses, goals)
    # First object of each variant in eight exteriors, six predetermined menu entries.
    oi = np.repeat(np.arange(32), 6)
    ai = np.tile([1, 6, 12, 18, 24, 33], 32)
    cmd = bank["actions"][ai]
    seed = bank["ids"][oi] // 4 * 13 + 49000
    lo, frames = simulate(kind, props[oi], cmd, seed, capture=True)
    hi, _ = simulate(kind, props[oi], cmd, seed, rate=1200)
    dist = np.linalg.norm(lo[:, :2] - hi[:, :2], axis=1) * 1000
    speed = np.linalg.norm(frames[-1, :, :2] - frames[-2, :, :2], axis=1) / (0.0333333)
    data["numerics"] = {
        "position_change_mm_median_p90_max": np.percentile(
            dist, [50, 90, 100]
        ).tolist(),
        "rail_disagreement": float(np.mean(lo[:, 3] != hi[:, 3])),
        "final_speed_over_20_mm_s": float(np.mean(speed > 0.02)),
        "final_speed_median_p90_mm_s": np.percentile(speed * 1000, [50, 90]).tolist(),
        "bank_replay_max_abs_difference": float(
            np.max(abs(lo - bank["poses"][oi, 0, ai]))
        ),
    }
    data["all_candidate_finger_contact"] = bank["poses"][..., 4].mean().item()
    data["all_candidate_rail_contact"] = bank["poses"][..., 3].mean().item()
    (D / f"{kind}-audit.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind")
    audit(parser.parse_args().kind)
