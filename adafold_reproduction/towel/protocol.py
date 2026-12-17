"""Assignment and scoring for the one-fling towel experiment. Uses Python 3.6+."""

import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean

UPSTREAM = "c5f35c785c6bc5d49282fb10117aa66ca04bf144"
METHODS = ("published", "speed-100", "speed-075", "speed-125")
SPEED = {"speed-100": 1.0, "speed-075": 0.75, "speed-125": 1.25}
TARGET_PERCENT = 85
PRACTICAL_POINTS = 5


# One physical size and color for every towel. Material variation follows the published generator.
def fabrics():
    rng = random.Random(24701202)
    return [
        {
            "id": i,
            "split": "training" if i < 8 else "development",
            "mass": rng.uniform(0.2, 2.0),
            "stiffness": [rng.uniform(0.85, 0.95) for _ in range(3)],
        }
        for i in range(14)
    ]


def trials():
    for cloth in fabrics():
        for pose in (0, 1):
            for repeat in range(2 if cloth["split"] == "training" else 6):
                seed = 100000 + 1000 * cloth["id"] + 100 * pose + repeat
                rng = random.Random(seed)
                offsets = []
                for _ in range(2):
                    radius = 0.002 * math.sqrt(rng.random())
                    theta = 2 * math.pi * rng.random()
                    offsets.append([radius * math.cos(theta), radius * math.sin(theta)])
                for method in METHODS:
                    yield {
                        "cloth": cloth["id"],
                        "split": cloth["split"],
                        "pose": pose,
                        "repeat": repeat,
                        "method": method,
                        "offset_m": offsets,
                        "id": "cloth{:02d}-pose{}-repeat{}-{}".format(
                            cloth["id"], pose, repeat, method
                        ),
                    }


def plan_digest():
    data = [UPSTREAM, TARGET_PERCENT, PRACTICAL_POINTS, fabrics(), list(trials())]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def select_speed(values):
    # In a tie prefer published speed, then the lower alternative.
    return max(SPEED_ORDER, key=values.__getitem__)


SPEED_ORDER = METHODS[1:]


def analyze(rows):
    expected = {t["id"]: t for t in trials()}
    data, matched = {}, {}
    versions = set()
    for row in rows:
        trial = expected.get(row["id"])
        if trial is None or any(row[k] != v for k, v in trial.items()):
            raise ValueError("Unexpected trial or assignment: " + row["id"])
        key = (row["cloth"], row["pose"], row["repeat"], row["method"])
        if key in data or not math.isfinite(row["coverage"]) or row["coverage"] < 0:
            raise ValueError("Duplicate or invalid measurement: " + row["id"])
        if (
            row["plan"] != plan_digest_cached
            or not row["start_image_hash"]
            or not row["start_hash"]
            or not row["grasp_hash"]
        ):
            raise ValueError("Missing or incorrect provenance: " + row["id"])
        # Grasp hashes include the shared perturbation. The cloth hash is common across repeats.
        for block, fingerprint in [
            (key[:2], (row["start_hash"], row["start_image_hash"])),
            (key[:3], row["grasp_hash"]),
        ]:
            if matched.setdefault(block, fingerprint) != fingerprint:
                raise ValueError(
                    "Methods did not start from matched conditions: " + row["id"]
                )
        versions.add((row["experiment_commit"], row["checkpoint_sha256"]))
        if len(versions) > 1 or not all(next(iter(versions))):
            raise ValueError(
                "Executions used different experiment code or controller weights"
            )
        data[key] = row["coverage"]
    if len(data) != len(expected):
        raise ValueError(
            "Expected {} distinct executions, received {}".format(
                len(expected), len(data)
            )
        )
    train = {
        m: mean(data[c, p, r, m] for c in range(8) for p in range(2) for r in range(2))
        for m in SPEED_ORDER
    }
    shared = select_speed(train)
    cloth_rows, choices = [], []
    for c in range(8, 14):
        shared_scores, reference_scores, savings = [], [], []
        for p in range(2):
            first = {m: mean(data[c, p, r, m] for r in range(3)) for m in SPEED_ORDER}
            chosen = select_speed(first)
            choices.append(
                {"cloth": c, "pose": p, "speed_chosen_from_first_three": chosen}
            )
            savings.extend(
                data[c, p, r, chosen] - data[c, p, r, shared] for r in range(3, 6)
            )
            shared_scores.extend(data[c, p, r, shared] for r in range(6))
            reference_scores.extend(data[c, p, r, "published"] for r in range(6))
        cloth_rows.append(
            dict(
                cloth=c,
                choosing_separately=mean(savings),
                shared_minus_published=mean(shared_scores) - mean(reference_scores),
                shared_coverage=mean(shared_scores),
                published_coverage=mean(reference_scores),
                shared_success=mean(x >= TARGET_PERCENT for x in shared_scores),
                published_success=mean(x >= TARGET_PERCENT for x in reference_scores),
            )
        )
    rng = random.Random(2470)
    intervals = {}
    for name in ("choosing_separately", "shared_minus_published"):
        values = [v[name] for v in cloth_rows]
        draws = sorted(mean(rng.choices(values, k=6)) for _ in range(20000))
        intervals[name] = {
            "mean": mean(values),
            "lower": draws[499],
            "upper": draws[19500],
        }
    return {
        "mean_development_coverage_percent": {
            "shared": mean(r["shared_coverage"] for r in cloth_rows),
            "published": mean(r["published_coverage"] for r in cloth_rows),
        },
        "development_executions_reaching_85_percent": {
            "shared": sum(
                data[c, p, r, shared] >= TARGET_PERCENT
                for c in range(8, 14)
                for p in range(2)
                for r in range(6)
            ),
            "published": sum(
                data[c, p, r, "published"] >= TARGET_PERCENT
                for c in range(8, 14)
                for p in range(2)
                for r in range(6)
            ),
            "attempts_per_method": 72,
        },
        "training_mean_coverage": train,
        "shared": shared,
        "development_by_cloth": cloth_rows,
        "choices": choices,
        "paired_differences_in_percentage_points": intervals,
        "plan": plan_digest_cached,
    }


plan_digest_cached = plan_digest()
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measurements",
        type=Path,
        help="Directory of completed physical execution records",
    )
    args = parser.parse_args()
    if args.measurements:
        records = [
            json.loads(p.read_text()) for p in sorted(args.measurements.glob("*.json"))
        ]
        print(json.dumps(analyze(records), indent=2))
    else:
        print(
            json.dumps(
                {
                    "plan": plan_digest_cached,
                    "materials": fabrics(),
                    "trials": list(trials()),
                },
                indent=2,
            )
        )
