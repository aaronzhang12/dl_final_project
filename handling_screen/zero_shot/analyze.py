"""Paired, exterior-clustered evaluation from the published choices and execution logs."""

import csv
import gzip
import json
import numpy as np
from bank import (
    frozen_file,
    ACTIONS,
    FAMILIES,
    GOALS,
    ART,
    groups,
    objects,
    reset_seed,
    score,
)

METRICS = ["pose_mm", "center_mm", "success"]
SEEDS = (31, 67)
IDS = groups("test")
FAMILY = np.array(IDS) % 5
ROW = {g: i for i, g in enumerate(IDS)}


def load():
    pose = np.full((len(IDS), 4, 2, len(ACTIONS), 3), np.nan)
    runs = 0
    with gzip.open(ART / "executions.csv.gz", "rt") as f:
        for row in csv.reader(f):
            if row[0] == "exterior":
                continue
            g, b, r, a, seed = map(int, row[:5])
            loc = (ROW[g], b, r, a)
            assert seed == reset_seed(g, r, "task") and np.isnan(pose[loc]).all()
            pose[loc] = list(map(float, row[5:]))
            runs += 1
    with gzip.open(ART / "decisions.csv.gz", "rt") as f:
        reader = csv.reader(f)
        header = next(reader)[4:]
        arr = np.full((len(header), len(IDS), 4, 2, len(GOALS)), -1, dtype=int)
        for row in reader:
            g, b, r, t = map(int, row[:4])
            assert arr[0, ROW[g], b, r, t] == -1
            arr[:, ROW[g], b, r, t] = list(map(int, row[4:]))
    assert arr.min() >= 0 and arr.max() < len(ACTIONS)
    scores = np.stack(
        [
            [score(obj, pose[i, b]) for b, obj in enumerate(objects(g))]
            for i, g in enumerate(IDS)
        ]
    )
    vals = {}
    choices = {}
    for name, pick in zip(header, arr):
        v = np.take_along_axis(scores, pick[..., None, None], axis=-2)[..., 0, :]
        assert np.isfinite(v).all()
        vals[name] = v
        choices[name] = pick
    return vals, choices, pose, runs


def resamples():
    rng = np.random.default_rng(191127)
    per = {
        name: rng.choice(np.where(FAMILY == k)[0], (10000, (FAMILY == k).sum()))
        for k, name in FAMILIES.items()
    }
    return {"all": np.concatenate(list(per.values()), axis=1), **per}


def evaluate():
    vals, choices, pose, runs = load()
    freeze = json.loads(frozen_file("freeze.json").read_text())
    baseline = freeze["baseline"]
    models = ["shared", "image"] + [
        f"{m}-{v}"
        for m in ("static", "pooled", "ordered", "shuffle", "tracked")
        for v in ("tray", "nudge", "both")
    ]

    def get(name):
        if name == "shared":
            return vals[name]
        base, _, suffix = name.partition("/")
        return np.mean(
            [vals[f"{base}_{s}" + ("_" + suffix if suffix else "")] for s in SEEDS],
            axis=0,
        )

    def summary(v):
        return dict(
            all=v.mean((0, 1, 2, 3)).tolist(),
            by_family={
                n: v[FAMILY == k].mean((0, 1, 2, 3)).tolist()
                for k, n in FAMILIES.items()
            },
            by_friction={
                k: v[:, sl].mean((0, 1, 2, 3)).tolist()
                for k, sl in [("low", slice(0, 2)), ("high", slice(2, 4))]
            },
        )

    bootstrap = resamples()

    def interval(x, ix, point):
        return [float(point), *np.percentile(x[ix].mean(1), [2.5, 97.5]).tolist()]

    def diff(a, b):
        d = get(a)[..., 0] - get(b)[..., 0]
        dm = d.mean((1, 2, 3))
        out = {
            "all": interval(dm, bootstrap["all"], dm.mean()),
            "by_family": {
                n: interval(dm, bootstrap[n], dm[FAMILY == k].mean())
                for k, n in FAMILIES.items()
            },
        }
        out["by_friction"] = {}
        for n, sl in [("low", slice(0, 2)), ("high", slice(2, 4))]:
            x = d[:, sl].mean((1, 2, 3))
            out["by_friction"][n] = interval(x, bootstrap["all"], x.mean())
        return out

    pairs = [(baseline, k) for k in models if k != baseline]
    for view in ("tray", "nudge", "both"):
        pairs.extend(
            [
                (f"{m}-{view}", f"ordered-{view}")
                for m in ("static", "pooled", "tracked", "shuffle")
            ]
        )
        for m in ("pooled", "ordered", "tracked"):
            pairs.append((f"{m}-{view}/wrong_load", f"{m}-{view}"))
    for m in ("pooled", "ordered", "tracked", "shuffle"):
        pairs.extend([(f"{m}-{v}", f"{m}-both") for v in ("nudge", "tray")])
    for v in ("nudge", "tray"):
        pairs.append((f"ordered-both/wrong_{v}", "ordered-both"))
    contrasts = {a + " minus " + b: diff(a, b) for a, b in pairs}
    info = {}
    for k in models:
        if k not in ("shared", "image") and not k.startswith(("shuffle", "static")):
            changed = np.mean(
                [choices[f"{k}_{s}"] != choices[f"{k}_{s}_wrong_load"] for s in SEEDS]
            )
            info[k] = float(changed)
    report = dict(
        metrics=METRICS,
        contrast_units="mm; mean, lower and upper 95% exterior bootstrap",
        test_exteriors=len(IDS),
        test_builds=len(IDS) * 4,
        test_decisions_per_policy=len(IDS) * 4 * 2 * 4,
        unique_executions=runs,
        baseline=baseline,
        summary={k: summary(get(k)) for k in models},
        paired=contrasts,
        swap_choice_changed=info,
        seed_results={k: summary(v)["all"] for k, v in vals.items()},
    )
    (ART / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def table_report(r):
    base = r["baseline"]
    p = r["paired"]
    s = r["summary"]

    def ci(a, b):
        v = p[a + " minus " + b]["all"]
        return f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"

    def vs(name):
        return "reference" if name == base else ci(base, name)

    lines = [
        "# Executed placement results",
        "",
        f"Positive paired differences favor the observed policy. Brackets give 95% intervals from 10,000 stratified exterior bootstrap draws. The validation-selected no-probe comparator was **{base}**.",
        "",
        "| Information and encoder | Gain over no-probe (mm) | Pose error (mm) | Center error (mm) | Success |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, x in s.items():
        m, c, h = x["all"]
        lines.append(f"| {k} | {vs(k)} | {m:.2f} | {c:.2f} | {h:.1%} |")
    lines += [
        "",
        "## Which observation supplied the gain?",
        "",
        "| Paired comparison (first error minus second) | Difference (mm) |",
        "|---|---:|",
    ]
    for a, b in [
        (base, "ordered-tray"),
        (base, "ordered-nudge"),
        ("ordered-nudge", "ordered-both"),
        ("ordered-tray", "ordered-both"),
        ("pooled-nudge", "pooled-both"),
        ("tracked-nudge", "tracked-both"),
        ("static-tray", "ordered-tray"),
        ("static-nudge", "ordered-nudge"),
        ("static-both", "ordered-both"),
    ]:
        lines.append(f"| {a} minus {b} | {ci(a,b)} |")
    lines += [
        "",
        "## Does order improve the decision?",
        "",
        "| Clips | Pooled minus ordered (mm) | Tracked minus ordered (mm) | Shuffled minus ordered (mm) |",
        "|---|---:|---:|---:|",
    ]
    for v in ("tray", "nudge", "both"):
        lines.append(
            "| "
            + v
            + " | "
            + " | ".join(
                ci(f"{m}-{v}", f"ordered-{v}") for m in ("pooled", "tracked", "shuffle")
            )
            + " |"
        )
    lines += [
        "",
        "## Family and friction comparisons",
        "",
        "Paired gain over the no-probe comparator in mm, equally weighted across exteriors.",
        "",
        "| Policy | Box | Cylinder | Triangle | Chamfered | Low friction | High friction |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in s:
        if k == base:
            continue
        pair = p[base + " minus " + k]
        cells = [*pair["by_family"].values(), *pair["by_friction"].values()]
        lines.append(
            "| " + k + " | " + " | ".join(f"{v[0]:+.2f}" for v in cells) + " |"
        )
    lines += [
        "",
        "Family and friction intervals below are for the primary contrast. The JSON includes paired intervals and absolute scores for every model.",
        "",
    ]
    prim = p[base + " minus ordered-both"]
    for family, v in {**prim["by_family"], **prim["by_friction"]}.items():
        lines.append(f"- {family}: {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}] mm")
    lines += [
        "",
        "## Matched-load exchange",
        "",
        "Each recipient keeps its task view, physics, friction, target and reset. The donor has the same exterior and the opposite fixed ballast sign.",
        "",
        "| Input exchanged | Wrong minus correct (mm) | Decisions that changed |",
        "|---|---:|---:|",
    ]
    for k, v in r["swap_choice_changed"].items():
        lines.append(f'| {k} | {ci(k+"/wrong_load",k)} | {v:.1%} |')
    for v in ("nudge", "tray"):
        lines.append(
            f'| ordered-both, only {v} exchanged | {ci("ordered-both/wrong_"+v,"ordered-both")} | — |'
        )
    lines += [
        "",
        f"All {r['test_exteriors']} test exteriors, {r['test_builds']} builds and {r['test_decisions_per_policy']:,} decisions per policy are included. Identical decisions share a physical execution on the same reset ({r['unique_executions']:,} distinct pushes).",
        "",
        "[Validation and checkpoint hashes](freeze.json) · [All metrics and intervals](results.json) · [Chosen actions](decisions.csv.gz) · [Measured executions](executions.csv.gz)",
    ]
    (ART / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    table_report(evaluate())
