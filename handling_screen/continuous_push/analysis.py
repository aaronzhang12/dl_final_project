"""Paired executed placement and contact accounting; unit of resampling is the exterior."""

import csv
import gzip
import json
import numpy as np
from physics import (
    BANK,
    DATA,
    FAMILIES,
    FULL,
    OUT,
    REF,
    SPLITS,
    loadcfg,
    metrics,
    objects,
)

IDS = SPLITS["test"]
BUDGETS = (0, 2, 5)


def paired(arr, ids=IDS):
    arr = np.asarray(arr).reshape(len(ids), -1).mean(1)
    rng = np.random.default_rng(3317)
    family = np.array(ids) % 5
    ix = np.concatenate(
        [
            rng.choice(np.flatnonzero(family == f), (10000, (family == f).sum()))
            for f in FAMILIES
        ],
        1,
    )
    return [float(arr.mean()), *np.percentile(arr[ix].mean(1), [2.5, 97.5]).tolist()]


def read():
    choices = {}
    with gzip.open(OUT / "choices.csv.gz", "rt") as f:
        reader = csv.reader(f)
        next(reader)
        for g, b, r, t, m, k, n, a in reader:
            key = (m, int(k), int(n))
            ix = IDS.index(int(g)), int(b), int(r), int(t)
            if key not in choices:
                choices[key] = np.full((len(IDS), 4, 2, 17), -1, np.int16)
            assert choices[key][ix] == -1
            choices[key][ix] = int(a)
    assert all(x.min() >= 0 for x in choices.values())
    return choices


def score_all(choices):
    cfg = loadcfg()
    goals = np.array(cfg["test_goals"] + cfg["reference_goals"] + [cfg["intended"]])
    ends = np.full((len(IDS), 4, 2, 512, 12), np.nan)
    oracle = {n: [] for n in (64, 512)}
    apparent = {n: [] for n in (64, 512)}
    credit = []
    clips = []
    direct = []
    ne = 0
    nf = 0
    for i, g in enumerate(IDS):
        obj = objects(g)
        with np.load(DATA / f"executed-{g}.npz") as f:
            rows = f["query"]
            ne += len(rows)
            b, r, a = rows[:, :3].astype(int).T
            assert len(set(zip(b, r, a))) == len(rows)
            ends[i, b, r, a] = rows[:, 3:]
            selected = f["directed"].astype(int)
            nf += len(f["first"])
            firstrow = {(int(x[0]), int(x[1])): x[2:] for x in f["first"]}
            direc = np.empty((4, 2, 17, 2))
            for b, t, a, v, success in selected:
                good = metrics(obj[b], firstrow[b, a][:3], goals[t])[-1]
                assert good == success
                for r in (0, 1):
                    reached = (
                        success or metrics(obj[b], ends[i, b, r, v, :3], goals[t])[-1]
                    )
                    direc[b, r, t] = [success, reached]
            direct.append(direc)
            if g in IDS[:8]:
                for n in (64, 512):
                    val = np.empty((4, 2, 17))
                    app = np.empty((4, 17))
                    for b, t, bank, a, err in f["oracle"]:
                        if bank != n:
                            continue
                        b, t, a = map(int, (b, t, a))
                        val[b, :, t] = metrics(obj[b], ends[i, b, :, a, :3], goals[t])[
                            :, 0
                        ]
                        app[b, t] = err
                    oracle[n].append(val)
                    apparent[n].append(app)
        with np.load(DATA / f"test-{g}.npz") as f:
            pp = f["probes"][:, 0]
            clips.append(pp)
            credit.append(
                [
                    metrics(o, v[:, None, :3], goals[None])[:, :, -1]
                    for o, v in zip(obj, pp)
                ]
            )
    values = {}
    for key, pick in choices.items():
        out = []
        for i, g in enumerate(IDS):
            rr = []
            for b, obj in enumerate(objects(g)):
                e = ends[i, b, np.arange(2)[:, None], pick[i, b]]
                assert np.isfinite(e).all()
                rr.append(metrics(obj, e[..., :3], goals))
            out.append(rr)
        values[key] = np.array(out)
    return (
        values,
        ends,
        {n: np.array(v) for n, v in oracle.items()},
        {n: np.array(v) for n, v in apparent.items()},
        np.array(credit),
        np.array(direct),
        np.array(clips),
        ne,
        nf,
    )


def analyze():
    cfg = json.loads((OUT / "freeze.json").read_text())
    shared = cfg["shared"]
    choices = read()
    v, ends, oracle, apparent, credit, direct, clips, ne, nf = score_all(choices)
    family = np.array(IDS) % 5

    def average(x):
        return dict(
            error_mm=x[..., 0].mean(),
            translation_mm=x[..., 1].mean(),
            rotation_deg_non_cyl=x[family != 1, ..., 2].mean(),
            success=x[..., 3].mean(),
        )

    def x(m, k, n):
        return v[m, k, n][..., :12, 0]

    methods = sorted(set(m for m, k, n in v))
    summary = {}
    gains = {}
    bank = {}
    diag = {}
    success = {}
    costs = {}
    for m in methods:
        summary[m] = {}
        bank[m] = {}
        for k in BUDGETS:
            summary[m][k] = {}
            for n in (64, 512):
                vals = v[m, k, n]
                primary = vals[..., :12, :]
                summary[m][k][n] = dict(
                    continuous=average(primary),
                    original=average(vals[..., 12:16, :]),
                    full_goal=average(vals[..., 16:, :]),
                    by_family={
                        name: primary[family == f, ..., 0].mean()
                        for f, name in FAMILIES.items()
                    },
                    by_friction=[
                        primary[:, sl, ..., 0].mean()
                        for sl in (slice(0, 2), slice(2, 4))
                    ],
                )
            dif = x(m, k, 64) - x(m, k, 512)
            new = choices[m, k, 512][..., :12] >= 64
            bank[m][k] = dict(
                paired_mm=paired(dif),
                novel_fraction=new.mean(),
                novel_only_gain_mm=float(dif[new].mean()) if new.any() else None,
                novel_help_fraction=(dif[new] > 1e-8).mean() if new.any() else None,
                practice_changed_fraction=(
                    choices[m, k, 512][..., :12] != choices[m, 0, 512][..., :12]
                ).mean(),
                practice_gain_relative_to_zero_mm=paired(x(m, 0, 512) - x(m, k, 512)),
            )
        if m in (shared, "nudge-video"):
            z = x(m, 0, 64)[:8] - x(m, 0, 512)[:8]
            diag[m] = paired(z, IDS[:8])
    validation = json.loads((OUT / "validation-shared.json").read_text())
    best_by_budget = {
        k: min(validation[str(k)], key=validation[str(k)].get) for k in BUDGETS
    }
    for k in BUDGETS:
        gains[k] = {}
        for name, first, last in [
            ("shared_to_nudge", shared, "nudge-video"),
            ("best_shared_at_budget_to_nudge", best_by_budget[k], "nudge-video"),
            ("image_to_nudge", "image", "nudge-video"),
            ("full_to_nudge", "full-video", "nudge-video"),
            ("nudge_motion_to_video", "nudge-motion", "nudge-video"),
            ("full_motion_to_video", "full-motion", "full-video"),
            ("scalar_full_to_video", "full-error", "full-video"),
        ]:
            gains[k][name] = paired(x(first, k, 512) - x(last, k, 512))
    for slot, method in enumerate(["nudge-video", "full-video"]):
        first = credit[:, :, slot, None, :].astype(bool)
        second = v[method, 0, 512][..., 3].astype(bool)
        for label, subset in [("all_goals", slice(0, 12)), ("intended", slice(16, 17))]:
            f = first[..., subset]
            s = second[..., subset]
            success[method + "_" + label] = dict(
                first=f.mean(),
                by_two=(f | s).mean(),
                mean_contacts_capped_two=2.0 - f.mean(),
            )
        disp = np.linalg.norm(clips[:, :, slot, :2], axis=-1)
        costs[method] = dict(
            mean_displacement_mm=disp.mean(),
            displacement_quantiles=np.percentile(disp, [10, 50, 90]).tolist(),
            tilt_over_30=(clips[:, :, slot, -1] > 30).mean(),
        )
    support_dist = []
    for g in IDS:
        with np.load(DATA / f"test-{g}.npz") as f:
            support_dist.append(np.linalg.norm(f["support"][..., :2], axis=-1))
    support_dist = np.asarray(support_dist)
    sequence = json.loads((OUT / "practice.json").read_text())["sequence"]
    practice_time = [round((REF[t["action"], 3] + 0.45) * 360) / 360 for t in sequence]
    budgets = {}
    for method in methods:
        filmed = method.startswith(("full-", "nudge-"))
        full = method.startswith("full-")
        first_time = (
            (round((FULL[3] + 0.45) * 360) / 360 if full else 0.60) if filmed else 0
        )
        first_dist = (
            costs["full-video" if full else "nudge-video"]["mean_displacement_mm"]
            if filmed
            else 0
        )
        budgets[method] = {}
        for k in BUDGETS:
            idx = choices[method, k, 512][..., :12]
            i, b, r, t = np.indices(idx.shape)
            query_disp = np.linalg.norm(ends[i, b, r, idx, :2], axis=-1).mean()
            query_time = (np.rint((BANK[idx, 3] + 0.45) * 360) / 360).mean()
            contacts = 1 + k + int(filmed)
            budgets[method][k] = dict(
                contacts_including_scored_push=contacts,
                motion_and_hold_s=first_time + sum(practice_time[:k]) + query_time,
                simulated_settling_s=0.125 * contacts,
                cumulative_displacement_mm=first_dist
                + support_dist[:, :, :k].sum(2).mean()
                + query_disp,
            )
    for label, subset in [("all_goals", slice(0, 12)), ("intended", slice(16, 17))]:
        dd = direct[..., subset, :]
        success["goal_directed_" + label] = dict(
            first=dd[..., 0].mean(),
            by_two=dd[..., 1].mean(),
            mean_contacts_capped_two=2.0 - dd[..., 0].mean(),
        )
        f = credit[:, :, 1, None, subset].astype(bool)
        n = credit[:, :, 0, None, subset].astype(bool)
        donef = f | v["full-video", 0, 512][..., subset, 3].astype(bool)
        donen = n | v["nudge-video", 0, 512][..., subset, 3].astype(bool)
        success["full_minus_nudge_by_two_" + label] = paired(
            (donef.astype(float) - donen) * 100
        )
    diag["oracle64_fresh"] = paired(oracle[64][..., :12], IDS[:8])
    diag["oracle512_fresh"] = paired(oracle[512][..., :12], IDS[:8])
    diag["fresh_opportunity"] = paired((oracle[64] - oracle[512])[..., :12], IDS[:8])
    diag["apparent_opportunity"] = paired(
        (apparent[64] - apparent[512])[..., :12], IDS[:8]
    )
    diag["apparent_best512"] = apparent[512][..., :12].mean()
    diag["oracle512_optimism"] = paired(
        oracle[512][..., :12] - apparent[512][:, :, None, :12], IDS[:8]
    )
    result = dict(
        placement=summary,
        bank=bank,
        paired=gains,
        diagnostic=diag,
        success=success,
        costs=costs,
        budget_costs=budgets,
        strongest_shared_at_budget=best_by_budget,
        query_executions=ne,
        directed_first_executions=nf,
        choices=sum(a.size for a in choices.values()),
        gap_reduction_0_to_5=paired(
            x(shared, 0, 512)
            - x("nudge-video", 0, 512)
            - x(shared, 5, 512)
            + x("nudge-video", 5, 512)
        ),
    )
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    return choices, v, ends


if __name__ == "__main__":
    analyze()
