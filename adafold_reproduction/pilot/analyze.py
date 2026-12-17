"""Compare the same continuation selector with and without the separate clip."""
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent / "results"
SETTINGS = list(itertools.product((20, 60, 100), repeat=2))
TRAJECTORIES = list(itertools.product((0.04, 0.08, 0.12), (0.0, 0.06)))


def distances(features):
    matrix = np.stack(features).reshape(len(features), -1).astype(float)
    return cdist(matrix, matrix) / np.sqrt(matrix.shape[1])


def normalized_distance(matrix, train, test):
    block = matrix[np.ix_(train, train)]
    typical = np.median(block[np.triu_indices(len(train), 1)])
    return matrix[test, train] / max(1e-12, typical)


def neighbor_estimate(train, values, distance):
    ranking = np.argsort(distance, kind="stable")[:3]
    weights = 1.0 / np.maximum(distance[ranking], 1e-8)
    return np.average(values[train[ranking]], axis=0, weights=weights)


def main():
    data = [dict(np.load(ROOT / f"e{e}_b{b}.npz")) for e, b in SETTINGS]
    scores = np.stack([item["scores"] for item in data])
    history, clips = [], []
    mask = data[0]["initial"][:, 1] > 0.005
    for item in data:
        assert np.array_equal(mask, item["initial"][:, 1] > 0.005)
        # Same material vertices in the moving half across resets. Both
        # feedback arms see identical, privileged within-fold geometry.
        after_grasp, after_opening = item["history"][:, mask]
        history.append([after_grasp - item["initial"][mask], after_opening - after_grasp])
        clips.append(np.stack([np.array(Image.fromarray(frame).resize((48, 48), Image.Resampling.BOX))
                               for frame in item["frames"]]))
    h_dist = distances(history)
    first_dist = distances([h[0] for h in history])
    opening_displacements = np.stack([h[1] for h in history])
    rgb_dist = distances(clips)
    methods = ("shared", "feedback", "feedback_and_rgb", "oracle")
    rows = []
    for i, (elastic, bend) in enumerate(SETTINGS):
        train = np.array([j for j in range(len(SETTINGS)) if j != i])
        hist = normalized_distance(h_dist, train, i)
        rgb = normalized_distance(rgb_dist, train, i)
        first = normalized_distance(first_dist, train, i)
        choices = [int(scores[train].mean(0).argmax()),
                   int(neighbor_estimate(train, scores, hist).argmax()),
                   int(neighbor_estimate(train, scores, (hist + rgb) / 2).argmax()),
                   int(scores[i].argmax())]
        forecast_error = {}
        for label, distance in (("feedback", first), ("feedback_and_rgb", (first + rgb) / 2)):
            predicted = neighbor_estimate(train, opening_displacements, distance)
            forecast_error[label] = float(1000 * np.linalg.norm(predicted - opening_displacements[i], axis=1).mean())
        rows.append(dict(elastic=elastic, bend=bend, triangular=float(data[i]["triangular"]),
                         action_ids=dict(zip(methods, choices)),
                         iou={name: float(scores[i, a]) for name, a in zip(methods, choices)},
                         opening_forecast_mm=forecast_error, all_iou=scores[i].tolist()))
    delta = np.array([r["iou"]["feedback_and_rgb"] - r["iou"]["feedback"] for r in rows])
    pairs = np.triu_indices(len(SETTINGS), 1)
    report = {
        "action_apex_height_inward_m": TRAJECTORIES, "per_setting": rows,
        "mean_iou": {m: float(np.mean([r["iou"][m] for r in rows])) for m in methods},
        "triangular_mean": float(np.mean([r["triangular"] for r in rows])),
        "feedback_plus_probe_mean_paired_gain": float(delta.mean()),
        "mean_opening_forecast_mm": {m: float(np.mean([r["opening_forecast_mm"][m] for r in rows]))
                                     for m in ("feedback", "feedback_and_rgb")},
        "wins_ties_losses": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
        "repeat_max_channel_difference": int(max(d["repeat_max_pixel_diff"] for d in data)),
        "max_pairwise_probe_rgb_rms_48px_0_255": float(rgb_dist[pairs].max()),
        "median_pairwise_probe_rgb_rms_48px_0_255": float(np.median(rgb_dist[pairs])),
        "max_pairwise_initial_rgb_rms_48px_0_255": float(distances([c[0] for c in clips])[pairs].max()),
    }
    (ROOT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_setting", "action_apex_height_inward_m")}, indent=2))


if __name__ == "__main__":
    main()
