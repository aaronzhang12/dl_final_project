"""Summarize landing predictions and action selections on held-out materials."""
import argparse
import csv
from pathlib import Path

import numpy as np
from collections import defaultdict
import json


def summarize(run_dir, output, landing_offset_study=False):
    reports = json.loads((run_dir/"runs.json").read_text())
    records = []
    overall_rmse = defaultdict(dict)
    for item in reports:
        seed = item["seed"]
        method = item["method"]
        if item["status"] != "evaluated":
            raise ValueError("Use the completed test evaluation directory.")
        data = json.loads((run_dir/("%s-%s.json" % (method, seed))).read_text())
        if data["split"] != "test":
            raise ValueError("Expected held-out test results.")
        if landing_offset_study:
            overall_rmse[method][seed] = data["offset_rmse"]
        selections = defaultdict(list)
        predictions = defaultdict(list)
        for selection in data["selections"]:
            selections[selection["material"]].append(selection)
        for row in data["predictions"]:
            predictions[row["material"]].append(row)
        for mat, choices in selections.items():
            pred = predictions[mat]
            def mean(k):
                return float(np.mean([c[k] for c in choices]))
            fixed = mean("fixed_error_widths")
            selected = mean("measured_center_error_widths")
            record = dict(material=mat, seed=seed, method=method,
                          signed_offset_mae=np.mean([abs(r["offset"]-r["predicted_offset"]) for r in pred]),
                          selected_error=selected, fixed_error=fixed,
                          improvement_over_fixed=fixed-selected,
                          gap_to_best_tested=selected-mean("oracle_error_widths"),
                          unsettled=sum(not r["settled"] for r in pred))
            if landing_offset_study:
                errors = [r["predicted_offset"] - r["offset"] for r in pred]
                record["signed_offset_rmse"] = float(np.sqrt(np.mean(np.square(errors))))
            records.append(record)
    output.mkdir(parents=True, exist_ok=False)
    with (output/"material_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    # Average seeds within material before resampling; reuse the same resampled materials across methods.
    mats = sorted({r["material"] for r in records})
    methods = sorted({r["method"] for r in records})
    summary = {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if landing_offset_study:
        labels = {"speed_only": "Speed", "image_only": "Speed + image",
                  "pooled_video": "Speed + image + probe videos"}
        fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
        x = np.arange(len(mats))
        for i, (method, label) in enumerate(labels.items()):
            values = {m: float(np.mean([r["signed_offset_rmse"] for r in records
                                        if r["method"] == method and r["material"] == m])) for m in mats}
            seed_rmse = overall_rmse[method]
            mean_rmse = float(np.mean(list(seed_rmse.values())))
            summary[method] = dict(rmse_by_seed=seed_rmse, mean_seed_rmse=mean_rmse,
                                   mean_seed_rmse_by_material=values)
            ax.bar(x + (i-1)*0.25, [values[m] for m in mats], width=0.24, label=label)
            print(f"{label}: held-out RMSE {mean_rmse:.5f}")
        ax.set_xticks(x, mats)
        ax.set_xlabel("Held-out cloth")
        ax.set_ylabel("Landing-offset RMSE (simulator units)")
        ax.set_title("Landing prediction on unseen cloths")
        ax.legend(frameon=False)
        fig.savefig(output/"held_out.png", dpi=180)
        plt.close(fig)
        (output/"summary.json").write_text(json.dumps(dict(materials=mats, results=summary),
                                                      indent=2, allow_nan=False))
        return
    samples = np.random.default_rng(2470).integers(0, len(mats), size=(5000, len(mats)))
    fig, axes = plt.subplots(1, 2, figsize=(9, max(3, .7*len(methods)+1)), constrained_layout=True)
    for i, method in enumerate(methods):
        summary[method] = {}
        for ax, field, title in zip(axes, ("signed_offset_mae", "improvement_over_fixed"),
                                   ("Landing offset MAE (sim units)", "Gain over fixed action (cloth widths)")):
            values = np.array([np.mean([r[field] for r in records if r["material"]==m and r["method"]==method])
                               for m in mats])
            lo, hi = np.percentile(values[samples].mean(axis=1), [2.5,97.5])
            summary[method][field] = dict(mean=float(values.mean()), lower=float(lo), upper=float(hi))
            ax.scatter(values, [i]*len(mats), s=15, alpha=.4, color="tab:blue")
            ax.hlines(i, lo, hi, color="black")
            ax.scatter(values.mean(), i, marker="D", s=22, color="black")
            ax.set_yticks(range(len(methods)), methods)
            ax.set_xlabel(title)
    axes[1].axvline(0, color="gray", linestyle="--", linewidth=1)
    fig.savefig(output/"held_out.png", dpi=160)
    plt.close(fig)
    (output/"summary.json").write_text(json.dumps(dict(materials=mats, results=summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test_run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--landing-offset-study", action="store_true",
                   help="Report held-out offset RMSE for the compact three-method study.")
    a = p.parse_args()
    summarize(a.test_run, a.output, a.landing_offset_study)
