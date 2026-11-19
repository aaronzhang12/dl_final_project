"""Original 16 vs continuous reference bank, tipping, goal coverage, and retained raw development rows."""

import json
import numpy as np
from physics import (
    DATA,
    OUT,
    RATE,
    REF,
    SPLITS,
    loadcfg,
    metrics,
    objects,
    parallel,
    seed,
)
from bank import ACTIONS
from collect import run as legacy
from data import endpoint


def case(g):
    old = []
    expanded = []
    for o in objects(g):
        old.append(
            [
                [
                    np.array(legacy(o, seed(g, r), "parking", a, rate=RATE))
                    * [1000, 1000, 180 / np.pi]
                    for a in ACTIONS
                ]
                for r in (0, 1)
            ]
        )
        expanded.append([[endpoint(o, seed(g, r), a)[0] for a in REF] for r in (0, 1)])
    return old, expanded


def main():
    rs = parallel(case, SPLITS["dev"])
    old = np.asarray([r[0] for r in rs])
    new = np.asarray([r[1] for r in rs])
    old = old.reshape(-1, 2, 16, 3)
    new = new.reshape(-1, 2, 64, 12)
    cfg = loadcfg()
    objs = [o for g in SPLITS["dev"] for o in objects(g)]
    # Select diverse targets from observed poses, requiring at least one third of builds
    # to get inside the locked tolerance on independent development executions.
    pool = np.array(cfg["source_goals"] + cfg["test_goals"])
    pool = np.vstack([pool, (pool[:64] + pool[64:128]) / 2])
    cov = np.array(
        [
            metrics(o, v[1, None, :, :3], pool[:, None, :])[:, :, -1].max(1)
            for o, v in zip(objs, new)
        ]
    ).mean(0)
    allowed = np.flatnonzero(cov >= 1 / 3)
    z = (pool - [100, 0, 0]) / [50, 50, 65]
    picked = [int(allowed[np.argmin(np.linalg.norm(z[allowed], axis=1))])]
    for _ in range(11):
        picked.append(
            int(
                allowed[
                    np.linalg.norm(z[allowed, None] - z[picked], axis=2).min(1).argmax()
                ]
            )
        )
    # Slight convex interpolation with a nearby observed goal avoids any exact source-goal reuse.
    novel = []
    for j in picked:
        order = np.argsort(np.linalg.norm(z - z[j], axis=1))
        novel.append(0.93 * pool[j] + 0.07 * pool[order[1]])
    goals = np.array(novel)
    cfg["test_goals"] = goals.tolist()
    (OUT / "settings.json").write_text(json.dumps(cfg, indent=2))
    stats = {}
    for label, poses in [("legacy16", old), ("continuous64", new[..., :3])]:
        costs = np.array(
            [
                metrics(o, row[:, None], goals[:, None])[..., 0]
                for o, row in zip(objs, poses)
            ]
        )
        vals = [
            costs[
                i,
                1,
                np.arange(len(goals)),
                costs[np.arange(len(objs)) // 4 != i // 4, 0].mean(0).argmin(1),
            ]
            for i in range(len(objs))
        ]
        stats[label] = np.mean(vals)
    actual = np.array(
        [
            metrics(o, v[1, None, :, :3], goals[:, None, :])[:, :, -1].max(1)
            for o, v in zip(objs, new)
        ]
    ).mean(0)
    stats.update(
        tip_fraction=float((new[..., -1] > 30).mean()),
        goal_coverage=actual.tolist(),
        goals=goals.tolist(),
    )
    (OUT / "development.json").write_text(json.dumps(stats, indent=2))
    np.savez_compressed(
        OUT / "development-rollouts.npz",
        original=old,
        continuous=new,
        goals=goals,
        gate_goals=np.load(DATA / "pilot.npz")["goals"],
        full=np.load(DATA / "pilot.npz")["full"],
    )


if __name__ == "__main__":
    main()
