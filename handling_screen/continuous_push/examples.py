"""Replay representative changed decisions and audit both physical endpoints."""

import gzip
import json
import numpy as np
from physics import BANK, DATA, FULL, OUT, loadcfg, objects, p, seed
from movies import movie
from analysis import read, score_all, IDS


def main():
    p.connect(p.DIRECT)
    cfg = loadcfg()
    goals = np.array(cfg["test_goals"] + cfg["reference_goals"] + [cfg["intended"]])
    c = read()
    v, ends, *_ = score_all(c)
    key = "nudge-video"
    report = {}
    with gzip.open(OUT / "ranking-examples.json.gz", "rt") as f:
        traces = json.load(f)

    def pair(name, title, k1, n1, k2, n2, want_positive, trace=False):
        a = c[key, k1, n1]
        b = c[key, k2, n2]
        gain = v[key, k1, n1][..., 0] - v[key, k2, n2][..., 0]
        mask = (a != b) & ((gain > 0) if want_positive else (gain < 0))
        mask[..., 12:] = False
        if trace:
            mask[4:] = False
            mask[:, :, 1] = False
            mask[:, :, :, 1:] = False
        if not want_positive:
            mask &= v[key, k2, n2][..., 3] == 0
        # Upright, visible examples represent the planar outlines accurately.
        for i, h, r, t in np.argwhere(mask):
            er = ends[i, h, r, [a[i, h, r, t], b[i, h, r, t]]]
            if (
                np.any(er[:, -1] > 10)
                or np.any(abs(er[:, 1]) > 80)
                or np.any(er[:, 0] > 165)
            ):
                mask[i, h, r, t] = False
        assert mask.any()
        ix = tuple(
            np.argwhere(mask)[np.argmin(abs(gain[mask] - np.median(gain[mask])))]
        )
        i, h, r, t = map(int, ix)
        g = IDS[i]
        o = objects(g)[h]
        act = [int(a[ix]), int(b[ix])]
        labels = (
            [f"{n1} candidates", f"{n2} candidates"]
            if n1 != n2
            else [f"{k1} practice pushes", f"{k2} practice pushes"]
        )
        result = movie(
            name,
            title,
            o,
            seed(g, 40 + r),
            goals[t],
            [
                (f"{label}  /  command {j}", "stroke", BANK[j])
                for label, j in zip(labels, act)
            ],
        )
        expected = [v[key, k1, n1][ix][0], v[key, k2, n2][ix][0]]
        np.testing.assert_allclose(
            np.array(result["errors"])[:, 0], expected, atol=1e-8
        )
        result.update(
            exterior=g,
            build=h,
            reset=r,
            goal=t,
            actions=act,
            paired_gain_mm=gain[ix],
            eligible=int(mask.sum()),
        )
        if trace:
            used = [
                z
                for z in traces
                if z["exterior"] == g
                and z["build"] == h
                and z["method"] == key
                and z["budget"] == k2
            ][0]
            result.update(
                practice_predicted=used["practice_prediction"],
                practice_observed=used["practice_observed"],
                coefficients=used["coefficients"],
                initial_prediction=[used["initial_mm"][j] for j in act],
                updated_prediction=[used["updated_mm"][j] for j in act],
                updated_ranks=[used["ranking"].index(j) + 1 for j in act],
            )
        report[name] = result

    pair(
        "candidate-winners",
        "Same goal and start  /  larger action bank",
        0,
        64,
        0,
        512,
        True,
    )
    pair(
        "practice-winners",
        "Same goal and start  /  practice update",
        0,
        512,
        5,
        512,
        True,
        True,
    )
    pair("failure", "A larger bank increases execution error", 0, 64, 0, 512, False)
    # Pick a visible upright prism near the median full-push displacement.
    candidates = []
    for g in IDS:
        if g % 5 not in (3, 4):
            continue
        with np.load(DATA / f"test-{g}.npz") as f:
            for b, ends in enumerate(f["probes"][:, 0]):
                if np.all(ends[:, -1] < 8) and np.all(
                    (ends[:, 0] < 150) & (abs(ends[:, 1]) < 75)
                ):
                    candidates.append((np.linalg.norm(ends[1, :2]), g, b))
    median = np.median([c[0] for c in candidates])
    _, g, b = min(candidates, key=lambda c: abs(c[0] - median))
    report["one-interaction"] = movie(
        "one-interaction",
        "One filmed contact  /  same container and reset",
        objects(g)[b],
        seed(g, 20),
        goals[-1],
        [
            ("Standardized nudge", "nudge", None),
            ("Standardized full push", "stroke", FULL),
        ],
    )
    report["one-interaction"].update(exterior=g, build=b, goal=16)
    (OUT / "examples.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
