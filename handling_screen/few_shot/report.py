"""Score the selected executions, check support isolation and plot paired confirmation results."""

import csv
import gzip
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from study import (
    BUDGETS,
    FAMILIES,
    IDS,
    METHODS,
    OUT,
    SEEDS,
    objects,
    plan,
    score,
    seed,
)

NAMES = {
    "shared": "Shared per goal",
    "image": "Initial image",
    "ordered-nudge": "Nudge",
    "ordered-both": "Nudge + tray",
}
INDEX = {g: i for i, g in enumerate(IDS)}


def load():
    cfg = plan()
    support_keys = set()
    with gzip.open(OUT / "practice.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            g, b, j, t, a, s = (
                int(row[k])
                for k in (
                    "exterior",
                    "build",
                    "practice_index",
                    "goal",
                    "action",
                    "reset_seed",
                )
            )
            assert (
                g in INDEX
                and b in range(4)
                and j in range(1, 6)
                and np.isfinite(float(row["error_mm"]))
            )
            assert cfg["sequence"][j - 1] == [t, a] and s == seed(g, j + 1)
            assert (g, b, s) not in support_keys
            support_keys.add((g, b, s))
    assert len(support_keys) == len(IDS) * 4 * 5
    costs = {}
    with gzip.open(OUT / "executions.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            g, b, q, a, s = (
                int(row[k])
                for k in ("exterior", "build", "query", "action", "reset_seed")
            )
            assert g in INDEX and b in range(4) and q in range(2) and a in range(16)
            assert s == seed(g, 7 + q) and (g, b, s) not in support_keys
            key = g, b, q, a
            assert key not in costs
            pose = [float(row[k]) for k in ("dx_m", "dy_m", "dyaw_rad")]
            costs[key] = score(objects(g)[b], np.asarray([pose]))[:, 0, 0]
    shape = (len(IDS), 4, 2, 4)
    chosen = {}
    measurements = {}
    expected = set()
    with gzip.open(OUT / "choices.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            g, b, q, t, a, k, s = (
                int(row[key])
                for key in (
                    "exterior",
                    "build",
                    "query",
                    "goal",
                    "action",
                    "practice",
                    "training_seed",
                )
            )
            m = row["method"]
            key = (m, k, s)
            assert (
                m in METHODS
                and k in BUDGETS
                and s in ((0,) if m == "shared" else SEEDS)
            )
            if key not in chosen:
                chosen[key] = np.full(shape, -1, dtype=np.int16)
                measurements[key] = np.full(shape, np.nan)
            ix = INDEX[g], b, q, t
            assert chosen[key][ix] == -1
            chosen[key][ix] = a
            measurements[key][ix] = costs[g, b, q, a][t]
            expected.add((g, b, q, a))
    assert expected == costs.keys()
    by_build = {}
    changes = {}
    for m in METHODS:
        seeds = (0,) if m == "shared" else SEEDS
        for k in BUDGETS:
            values = [measurements[m, k, s] for s in seeds]
            assert np.isfinite(values).all()
            by_build[m, k] = np.mean(values, axis=(0, 3, 4))
            changes[m, k] = np.mean([chosen[m, k, s] != chosen[m, 0, s] for s in seeds])
    return by_build, changes, len(costs)


def summarize():
    builds, changes, n_exec = load()
    avg = {key: value.mean(1) for key, value in builds.items()}
    family = np.array(IDS) % 5
    rng = np.random.default_rng(61021)
    strata = [np.flatnonzero(family == f) for f in FAMILIES]
    draws = np.concatenate([rng.choice(ix, (10000, len(ix))) for ix in strata], 1)
    curves = {}
    for m in METHODS:
        curves[m] = {}
        for k in BUDGETS:
            x = avg[m, k]
            curves[m][str(k)] = dict(
                error_mm=x.mean(),
                pointwise_ci=np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist(),
                changed_fraction=changes[m, k],
                by_family={name: x[family == f].mean() for f, name in FAMILIES.items()},
                by_friction={
                    name: builds[m, k][:, sl].mean()
                    for name, sl in [("low", slice(0, 2)), ("high", slice(2, 4))]
                },
            )
    differences = {}
    for m in ("shared", "image"):
        for k in BUDGETS:
            differences[f"{m}{k}-nudge{k}"] = avg[m, k] - avg["ordered-nudge", k]
        differences[f"{m}_gap_reduction"] = (
            differences[f"{m}0-nudge0"] - differences[f"{m}5-nudge5"]
        )
        for k in (0, 2):
            differences[f"{m}5-nudge{k}"] = avg[m, 5] - avg["ordered-nudge", k]
    x = np.stack(list(differences.values()), 1)
    theta = x.mean(0)
    # Use the same resampled exteriors for all contrasts; avoid a large 3-D temporary.
    boot = np.stack([row[draws].mean(1) for row in x.T], 1)
    se = boot.std(0, ddof=1)
    assert np.all(se > 0)
    crit = np.quantile(np.max(abs(boot - theta) / se, axis=1), 0.95)
    contrasts = {
        name: [float(t), float(t - crit * sd), float(t + crit * sd)]
        for name, t, sd in zip(differences, theta, se)
    }
    report = dict(
        exteriors=len(IDS),
        builds=len(IDS) * 4,
        queries_per_selector=len(IDS) * 32,
        practice_executions=len(IDS) * 20,
        query_executions=n_exec,
        max_stat_critical=crit,
        curves=curves,
        simultaneous_contrasts_mm=contrasts,
    )
    (OUT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return curves


def plot(curves):
    fig, ax = plt.subplots(figsize=(8.3, 4.8), layout="constrained")
    colors = ("#4b5263", "#af5a26", "#007668", "#3978a3")
    for m, color, marker in zip(METHODS, colors, ("s", "^", "o", "D")):
        vals = [curves[m][str(k)] for k in BUDGETS]
        y = np.asarray([v["error_mm"] for v in vals])
        lo, hi = np.asarray([v["pointwise_ci"] for v in vals]).T
        ax.errorbar(
            BUDGETS,
            y,
            yerr=[y - lo, hi - y],
            color=color,
            marker=marker,
            capsize=4,
            linestyle="--" if m == "ordered-both" else "-",
            label=NAMES[m],
            linewidth=2,
        )
    ax.set(
        xticks=BUDGETS,
        xlabel="Practice pushes per container",
        ylabel="Executed placement error (mm)",
        title="First placement push after shared practice on 160 new exteriors",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(OUT / "practice-curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(summarize())
