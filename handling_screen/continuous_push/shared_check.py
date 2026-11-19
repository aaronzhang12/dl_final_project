"""Validation-only menu choice, plus an explicitly rehearsed shared-bank diagnostic."""

import json
import numpy as np
from physics import BANK, DATA, OUT, SPLITS, objects, metrics, parallel, seed
from data import endpoint, store


def design():
    from policies import Setup, corrected, SHARED, BUDGETS

    setup = Setup()
    scores = {}
    ys = []
    lam = json.loads((OUT / "freeze.json").read_text())["penalty"]
    for g in SPLITS["val"]:
        with np.load(DATA / f"val-{g}.npz") as f:
            raw = {
                k: f[k]
                for k in (
                    "views",
                    "clips",
                    "support_views",
                    "probe_view",
                    "probes",
                    "support",
                )
            }
        with np.load(DATA / f"all512-val-{g}.npz") as f:
            ep = f["endpoints"]
        for b, o in enumerate(objects(g)):
            q, s, _ = setup.predictions(raw, b)
            y = metrics(
                o,
                np.vstack([raw["support"][b, :, :3], raw["probes"][b, 0, 1, :3]]),
                setup.sg,
            )[:, 0]
            cost = metrics(o, ep[b, None, :, :3], setup.goals[:, None])[..., 0]
            ys.append(cost)
            for m in SHARED:
                for k in BUDGETS:
                    pred, _ = corrected(q[m], s[m], y, setup.s[:, 1:], setup, k, lam)
                    for n in (64, 512):
                        a = pred[0, :, :n].argmin(1)
                        scores[m, k, n] = (
                            scores.get((m, k, n), 0.0)
                            + cost[np.arange(12), a[:12]].mean()
                        )
    mean = np.mean(ys, 0)
    winners = {
        k: list(
            min(
                [(m, n) for m in SHARED for n in (64, 512)],
                key=lambda pair: scores[pair[0], k, pair[1]],
            )
        )
        for k in BUDGETS
    }
    (OUT / "shared-check-design.json").write_text(
        json.dumps(
            dict(
                validation_best=winners,
                reference_actions=mean[:, :64].argmin(1).tolist(),
                expanded_actions=mean.argmin(1).tolist(),
                validation_scores={str(key): v / len(ys) for key, v in scores.items()},
            ),
            indent=2,
        )
    )


def collect(g):
    design = json.loads((OUT / "shared-check-design.json").read_text())
    ids = sorted(set(design["reference_actions"] + design["expanded_actions"]))
    poses = np.asarray(
        [
            [[endpoint(o, seed(g, 40 + r), BANK[a])[0] for a in ids] for r in (0, 1)]
            for o in objects(g)
        ]
    )
    store(f"shared-check-{g}", actions=ids, endpoints=poses)


def report():
    from policies import BUDGETS, goal_list
    from analysis import paired, read, score_all, IDS

    choices = read()
    v, *_ = score_all(choices)
    d = json.loads((OUT / "shared-check-design.json").read_text())
    rows = []
    for g in IDS:
        with np.load(DATA / f"shared-check-{g}.npz") as f:
            cost = [
                metrics(o, ep[:, None, :, :3], goal_list()[:, None])[..., 0]
                for o, ep in zip(objects(g), f["endpoints"])
            ]
            lookup = {a: i for i, a in enumerate(f["actions"])}
        rows.append(
            [
                np.asarray(cost)[:, :, np.arange(12), [lookup[a] for a in d[key][:12]]]
                for key in ("reference_actions", "expanded_actions")
            ]
        )
    arr = np.array(rows)
    out = {
        "rehearsed64": paired(arr[:, 0]),
        "rehearsed512": paired(arr[:, 1]),
        "rehearsed64_minus_512": paired(arr[:, 0] - arr[:, 1]),
        "conservative": {},
    }
    for k in BUDGETS:
        m, n = d["validation_best"][str(k)]
        y = v[m, k, n][..., :12, 0]
        out["conservative"][k] = dict(
            prior=m,
            bank=n,
            actual=y.mean(),
            gain_from_nudge=paired(y - v["nudge-video", k, 512][..., :12, 0]),
        )
    out["rehearsed512_minus_trained_nudge0"] = paired(
        arr[:, 1] - v["nudge-video", 0, 512][..., :12, 0]
    )
    (OUT / "shared-check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "design":
        design()
    elif sys.argv[1] == "execute":
        parallel(collect, SPLITS["test"])
    else:
        report()
