"""Verify grouping, RGB channels, paired replays, and parity with the locked score."""

import json
import sys
import numpy as np
from bank import (
    HERE,
    DATA,
    ART,
    SPLITS,
    GOALS,
    ACTIONS,
    RATE,
    groups,
    objects,
    reset_seed,
    run,
    p,
    score,
)
from analyze import load, IDS


def audit():
    sys.path.insert(0, str(HERE.parent / "motion_v2"))
    from replay import error

    sets = [set(groups(s)) for s in SPLITS]
    assert all(a.isdisjoint(b) for i, a in enumerate(sets) for b in sets[i + 1 :])
    seeds = [
        reset_seed(g, r, kind)
        for subset in sets
        for g in subset
        for r in (0, 1)
        for kind in ("nudge", "pulse", "task")
    ]
    assert len(seeds) == len(set(seeds))
    vals, choices, poses, _ = load()
    raw = []
    ends = []
    for i, g in enumerate(IDS):
        with np.load(DATA / "test" / f"{g}.npz") as f:
            assert set(f.files) == {"clips", "views"}
            clips = f["clips"].reshape(4, 2, 2, 12, 64, 64, 3)
            for b in (0, 2):
                pair = clips[[b, b + 1]].astype(np.int16)
                raw.append((pair[1] != pair[0]).any(-1).mean((-1, -2)))
                m = (pair[..., 2] - pair[..., 0] > 50) & (
                    pair[..., 2] - pair[..., 1] > 10
                )
                yy, xx = np.indices((64, 64))
                centers = np.stack(
                    [(m * v).sum((-1, -2)) / m.sum((-1, -2)).clip(1) for v in (xx, yy)],
                    -1,
                )
                travel = centers[:, :, :, -1] - centers[:, :, :, 0]
                ends.append(np.linalg.norm(travel[1] - travel[0], axis=-1))
    pix = np.array(raw)
    diff = np.array(ends)
    result = {
        "split_counts": [len(s) for s in sets],
        "distinct_seeds": len(set(seeds)),
        "matched_ballast_rgb": {
            name: {
                "first_frame_fraction_identical": float((pix[:, :, j, 0] == 0).mean()),
                "first_frame_mean_fraction_pixels_changed": float(
                    pix[:, :, j, 0].mean()
                ),
                "final_frame_mean_fraction_pixels_changed": float(
                    pix[:, :, j, -1].mean()
                ),
                "median_change_in_visible_center_travel_px": float(
                    np.median(diff[:, :, j])
                ),
            }
            for j, name in enumerate(("nudge", "tray"))
        },
    }
    p.connect(p.DIRECT)
    max_diff = 0
    checks = 0
    max_metric = 0
    for i, g in enumerate(IDS):
        j = i % 4
        r = i % 2
        obj = objects(g)[j]
        ref = int(choices["ordered-both_31"][i, j, r, 0])
        pose = run(obj, reset_seed(g, r, "task"), "parking", ACTIONS[ref], rate=RATE)
        max_diff = max(max_diff, float(np.abs(poses[i, j, r, ref] - pose).max()))
        with np.load(DATA / "test" / f"{g}.npz") as f:
            assert np.array_equal(
                run(obj, reset_seed(g, r, "task"), "initial_view", 0, rate=RATE),
                f["views"][2 * j + r],
            )
        truth = score(obj, np.array([pose]))[:, 0]
        expected = [error(obj, pose, goal) for goal in GOALS]
        max_metric = max(max_metric, float(abs(truth - expected).max()))
        checks += 1
    p.disconnect()
    assert max_diff < 1e-10 and max_metric < 1e-9
    result.update(
        replay_checks=checks,
        max_endpoint_discrepancy=max_diff,
        max_metric_discrepancy=max_metric,
        finite_choices=all(np.isfinite(v).all() for v in vals.values()),
    )
    (ART / "audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    audit()
