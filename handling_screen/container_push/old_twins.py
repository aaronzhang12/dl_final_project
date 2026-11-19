"""Fresh, matched resets for the frozen regular-pushing model."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "motion_v2"))
from replay import error  # noqa: E402
from parking import run, p  # noqa: E402
from unseen import Forward, NEW, GOALS, actions, pixels  # noqa: E402


def simulate(obj, seed, task, action, interface, **kwargs):
    if interface == "original":
        return run(obj, seed, task, action, **kwargs)
    props = obj.copy()
    props[5] = 1.0
    table, finger = (obj[5], 0.20) if interface == "table" else (0.35, 0.5 * obj[5])
    return run(
        props,
        seed,
        task,
        action,
        tray_friction=table,
        fingertip_friction=finger,
        **kwargs,
    )


def main(interface):
    old = HERE.parent / "motion_v2"
    objs = np.load(old / "parking-transfer.npz")["objects"]
    model = Forward("ordered")
    model.load_state_dict(torch.load(old / "push-forward.pt", weights_only=True))
    p.connect(p.DIRECT)
    clips = np.array(
        [
            [
                simulate(obj, 718400 + i // 4, probe, 0, interface)
                for probe in ("nudge", "pulse")
            ]
            for i, obj in enumerate(objs)
        ]
    )
    with torch.no_grad():
        pred = model(pixels(clips), actions(NEW)).numpy()
    costs = []
    for i, obj in enumerate(objs):
        picks = []
        for twin in (i, i ^ 2, i ^ 1, i ^ 3):
            decoded = pred[twin]
            yaw = np.arctan2(decoded[:, 3], decoded[:, 2]) / (2 if obj[0] == 0 else 1)
            pose = np.column_stack((decoded[:, :2] / 10, yaw))
            picks.append(
                [np.argmin([error(obj, v, g)[0] for v in pose]) for g in GOALS]
            )
        scores = []
        for r in range(2):
            seed = 738201 + 2 * (i // 4) + r
            actual = {
                a: simulate(obj, seed, "parking", NEW[a], interface, rate=360)
                for a in np.unique(picks)
            }
            scores.append(
                [[error(obj, actual[a], g) for a, g in zip(m, GOALS)] for m in picks]
            )
        costs.append(scores)
    mean = np.asarray(costs).mean((1, 3)).reshape(-1, 4, 4, 3).mean(1)
    delta = mean - mean[:, :1]
    boot = np.random.default_rng(7902).choice(len(mean), (5000, len(mean)))
    report = {
        name: {
            "pose_mm": float(mean[:, j, 0].mean()),
            "success": float(mean[:, j, 2].mean()),
            "penalty_mm": float(delta[:, j, 0].mean()),
            "penalty_95": np.percentile(
                delta[boot, j, 0].mean(1), [2.5, 97.5]
            ).tolist(),
        }
        for j, name in enumerate(
            ["correct", "opposite_friction", "opposite_ballast", "both"]
        )
    }
    name = (
        "old-twins.json" if interface == "original" else f"old-{interface}-twins.json"
    )
    (HERE / name).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--interface", choices=("original", "table", "finger"), default="original"
    )
    main(parser.parse_args().interface)
