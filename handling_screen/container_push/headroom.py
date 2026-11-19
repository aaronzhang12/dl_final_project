"""Compare retained property information when action choice uses the opposite repeat."""

import json
import numpy as np
from assets import BANK, D, HOLDOUT, NAMES, EXTRA
from learn import metric


def analyze(fixed):
    delta = {}
    scores = {}
    scans = range(len(NAMES), len(NAMES) + len(EXTRA)) if fixed else sorted(HOLDOUT)
    for scan in scans:
        for v in ((31, 32, 33) if fixed else (8, 9)):
            poses = np.load(BANK / f"{'fixed' if fixed else 'build'}-{scan}-{v}.npz")[
                "poses"
            ]
            ids = np.array(list(np.ndindex((2, 8) if fixed else (2, 2, 6))))
            cost, ok = metric(poses)

            def choose(name, groups):
                values = []
                for i, include in enumerate(groups):
                    choice = cost[include].mean(0)[::-1].argmin(-1)[..., None]
                    values.append(
                        [
                            np.take_along_axis(t[i], choice, -1).mean()
                            for t in (cost, ok)
                        ]
                    )
                scores.setdefault(name, []).append(np.mean(values, axis=0))

            choose("exterior", np.ones((len(ids), len(ids)), bool))
            choose("all_properties", np.eye(len(ids), dtype=bool))
            for j, label in enumerate(
                ["contact_stiffness", "contents"]
                if fixed
                else ["table", "supports", "contents"]
            ):
                choose(label, ids[:, j, None] == ids[:, j])

            def pairs(label, pair, mask):
                a = poses[mask]
                b = poses[pair[mask]]
                c = cost[mask]
                k = cost[pair[mask]]
                # Use the independent repeat to choose with known property or average across its twins.
                full = c[:, ::-1].argmin(-1)[..., None]
                shared = ((c + k) / 2)[:, ::-1].argmin(-1)[..., None]
                gain = np.take_along_axis(c, shared, -1) - np.take_along_axis(
                    c, full, -1
                )
                shift = np.linalg.norm((a[..., :2] - b[..., :2]) * 1000, axis=-1)
                angle = np.rad2deg(abs(np.angle(np.exp(1j * (a[..., 2] - b[..., 2])))))
                delta.setdefault(label, []).append(
                    [shift.mean(), angle.mean(), gain.mean()]
                )

            n = np.arange(len(ids))
            if fixed:
                pairs("contact_stiffness", n ^ 8, n >= 0)
                pairs("contact_stiffness_empty", n ^ 8, ids[:, -1] == 0)
                pairs("mount_stiffness", n ^ 2, ids[:, -1] >= 4)
                pairs("mount_damping", n ^ 1, ids[:, -1] >= 4)
                pairs("loose_shape", n ^ 1, np.isin(ids[:, -1], [2, 3]))
                pairs("empty_bonded", n ^ 1, ids[:, -1] < 2)
            else:
                pairs("table", (n + 12) % 24, n >= 0)
                pairs("supports", (n // 12) * 12 + (n % 12 + 6) % 12, n >= 0)
                pairs("lining", n ^ 1, ids[:, -1] >= 2)
                pairs(
                    "loose_shape",
                    np.where(ids[:, -1] < 4, n + 2, n - 2),
                    ids[:, -1] >= 2,
                )
    return {
        "opposite_repeat": ["pose_cost_mm", "success_fraction"],
        "conditional": {k: np.mean(a, 0).tolist() for k, a in scores.items()},
        "twin_metrics": [
            "same_action_center_shift_mm",
            "same_action_yaw_shift_deg",
            "value_of_knowing_property_mm",
        ],
        "twin": {k: np.mean(a, 0).tolist() for k, a in delta.items()},
    }


if __name__ == "__main__":
    (D / "headroom.json").write_text(
        json.dumps(
            {k: analyze(f) for k, f in [("mixed", False), ("fixed", True)]}, indent=2
        )
        + "\n"
    )
