"""Audit the matched training flings and evaluate speed choices using their planned grasps."""

import argparse
from collections import Counter
import hashlib
import json
from math import tan, radians
from pathlib import Path
from statistics import mean

import numpy as np

from protocol import METHODS, SPEED_ORDER, TARGET_PERCENT, select_speed, trials


def read(path):
    return json.loads(path.read_text())


def opening_frame(output, record):
    with np.load(output / "frames" / (record["id"] + ".npz"), allow_pickle=False) as archive:
        steps = archive["step"]
        frames = archive["rgb"]
        if len(steps) != len(frames) or steps[0] != 0 or steps[-1] != record["steps"] or np.any(np.diff(steps) < 0):
            raise ValueError("Frame schedule differs from execution " + record["id"])
        frame = np.ascontiguousarray(frames[0])
    h = hashlib.sha256(str((frame.shape, frame.dtype)).encode() + frame.tobytes()).hexdigest()
    if h != record["start_image_hash"]:
        raise ValueError("Opening frame differs from its record " + record["id"])
    return frame


def pickup_geometry(frame, grasp):
    if grasp is None:
        return {"category": "no proposed pair", "points": []}
    # All towels in this pilot are pink against a dark background. White grippers
    # have no red-green contrast. Bounds are measured before the robot moves.
    y, x = np.where(frame[:, :, 0].astype(float) - frame[:, :, 1] > 15)
    if not len(x):
        raise ValueError("No towel visible in the opening frame")
    low = np.array([x.min(), y.min()])
    extent = np.array([x.max(), y.max()]) - low
    if frame.shape != (256, 256, 3) or np.any(extent <= 0):
        raise ValueError("Unexpected camera or empty towel silhouette")
    # In this saved overhead view image right is -world Z and down is +world X.
    # Use FlingBot's camera height and field of view for nominal pickup coordinates.
    focal = 128 / tan(radians(39.5978 / 2))
    points = []
    for hand in ("p1", "p2"):
        wx, wy, wz = grasp[hand]
        pixel = 127.5 + focal * np.array([-wz, wx]) / (2 - wy)
        points.append(((pixel - low) / extent).tolist())
    along = np.array(points)[:, np.argmax(extent)]
    end_distance = min(max(along), max(1 - along))
    return {
        "points": points,
        "silhouette_bounds": [low.tolist(), (low + extent).tolist()],
        "long_axis": "horizontal" if extent[0] >= extent[1] else "vertical",
        "fraction_from_common_end": float(end_distance),
        "category": "same end" if end_distance <= 1 / 3 else "other",
    }


def collect(output):
    expected = [r for r in trials() if r["split"] == "training"]
    study = Path(__file__).resolve().parent
    smoke = read(study / "results/initial-flings/cloth00-pose0-repeat0-published.json")
    groups = {}
    for trial in expected:
        row = read(output / "measurements" / (trial["id"] + ".json"))
        if any(row[k] != trial[k] for k in ("id", "split", "cloth", "pose", "repeat", "method")):
            raise ValueError("Unexpected assignment " + trial["id"])
        if not np.allclose(row["offset_m"], trial["offset_m"], rtol=0, atol=1e-12):
            raise ValueError("Unexpected grasp perturbation " + row["id"])
        if any(row[k] != smoke[k] for k in ("plan", "experiment_commit", "checkpoint_sha256")):
            raise ValueError("Unexpected simulator plan, code or weights " + row["id"])
        if not np.isclose(row["coverage"], 100 * row["final_area_m2"] / row["flat_area_m2"]):
            raise ValueError("Inconsistent settled area " + row["id"])
        frame = opening_frame(output, row)
        key = row["cloth"], row["pose"]
        if key not in groups:
            groups[key] = (pickup_geometry(frame, row["grasp"]), [])
        groups[key][1].append(row)

    starts = []
    for (cloth, pose), (geometry, rows) in sorted(groups.items()):
        common = ("start_hash", "start_image_hash", "grasp", "flat_area_m2")
        if any(r[k] != rows[0][k] for r in rows for k in common):
            raise ValueError("Methods did not share the saved start and nominal grasps")
        for repeat in range(2):
            block = [r for r in rows if r["repeat"] == repeat]
            if len(block) != 4 or any(r["grasp_hash"] != block[0]["grasp_hash"] or
                                      r["offset_m"] != block[0]["offset_m"] for r in block):
                raise ValueError("Methods did not share the same pickup and offsets")
        starts.append(dict(cloth=cloth, pose=pose, **geometry,
                           initial_coverage=mean(r["initial_coverage"] for r in rows),
                           outcomes={m: [r["coverage"] for r in rows if r["method"] == m]
                                     for m in METHODS}))
    return starts


def best_speed(starts):
    return select_speed({m: mean(mean(s["outcomes"][m]) for s in starts) for m in SPEED_ORDER})


def analyze(starts):
    names = ("shared", "by_fold", "by_pickup")
    for start in starts:
        train = [s for s in starts if s["cloth"] != start["cloth"]]
        choices = {"shared": best_speed(train)}
        for name, field in (("by_fold", "pose"), ("by_pickup", "category")):
            subset = [s for s in train if s[field] == start[field]]
            choices[name] = best_speed(subset) if subset else choices["shared"]
        start["speed_from_other_seven_materials"] = choices

    def stats(values):
        return {"mean_percent": mean(values), "reached_85": sum(v >= TARGET_PERCENT for v in values),
                "attempts": len(values)}
    comparisons = {}
    for name in names:
        comparisons[name] = stats([v for s in starts
                                   for v in s["outcomes"][s["speed_from_other_seven_materials"][name]]])
    return {"frozen_shared_speed": best_speed(starts),
            "each_motion": {m: stats([v for s in starts for v in s["outcomes"][m]]) for m in METHODS},
            "speed_chosen_using_other_seven_materials": comparisons,
            "saved_starts_by_category": dict(Counter(s["category"] for s in starts)),
            "starts": starts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Saved Oscar output directory")
    parser.add_argument("destination", type=Path, help="JSON file for the checked results")
    args = parser.parse_args()
    result = analyze(collect(args.output))
    frozen = read(args.output / "single-motion-from-training.json")
    if frozen["method"] != result["frozen_shared_speed"]:
        raise ValueError("Calculated speed differs from the choice frozen on Oscar")
    args.destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
