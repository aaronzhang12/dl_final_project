import json
import time
import numpy as np
from physics import (
    BANK,
    DATA,
    FULL,
    OLD,
    OUT,
    RANGES,
    REF,
    SPLITS,
    metrics,
    objects,
    p,
    parallel,
    rollout,
    seed,
)


def sweep(g):
    out = []
    hit = []
    tilt = []
    clearance = []
    for b, obj in enumerate(objects(g)):
        rows = []
        for r in range(2):
            poses = []
            for a in REF:
                pose, _, meta = rollout(obj, seed(g, r), a, contact=True)
                poses.append(pose)
                hit.append(meta["contact"])
                tilt.append(meta["tilt_deg"])
                clearance.append(meta["clearance_m"])
            rows.append(poses)
        out.append(rows)
    return out, np.mean(hit), np.percentile(tilt, 99), min(clearance)


def pilot():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = parallel(sweep, SPLITS["dev"])
    wall = time.perf_counter() - start
    poses = np.array([r[0] for r in rows])
    objs = [o for g in SPLITS["dev"] for o in objects(g)]
    flat = poses.reshape(-1, 2, 64, 3)
    # Reachable goals sampled in an empirical distribution: target is interpolated between
    # two neighbors in a development-only cloud of observed poses. No confirmation labels.
    cloud = flat[:, 0].reshape(-1, 3)
    cloud = cloud[
        (cloud[:, 0] > 48)
        & (cloud[:, 0] < 155)
        & (abs(cloud[:, 1]) < 70)
        & (abs(cloud[:, 2]) < 85)
    ]

    def goals(n, s):
        rng = np.random.default_rng(s)
        base = cloud[rng.integers(len(cloud), size=n)]
        result = []
        for point in base:
            dist = np.linalg.norm((cloud - point) / [30, 25, 30], axis=1)
            friend = cloud[np.argsort(dist)[rng.integers(1, 14)]]
            result.append(point + (friend - point) * rng.random())
        return np.array(result)

    devgoals = goals(24, 122)
    srcgoals = goals(128, 123)
    target = goals(12, 124)
    costs = np.array(
        [
            metrics(o, row[:, None, :, :], devgoals[:, None, :])[..., 0]
            for o, row in zip(objs, flat)
        ]
    )
    gain = []
    tracked = []
    examples = []
    for i in range(len(flat)):
        keep = np.arange(len(flat)) // 4 != i // 4
        common = costs[keep, 0].mean(0).argmin(-1)
        best = costs[i, 0].argmin(-1)
        t = np.arange(len(devgoals))
        gain.append(costs[i, 1, t, common] - costs[i, 1, t, best])
        tracked.append(abs(costs[i, 1, t, best] - costs[i, 0, t, best]))
        other = costs[i ^ 1, 0].argmin(-1)
        examples.append(costs[i, 1, t, other] - costs[i, 1, t, best])
    # Canonical full script's intended target derived from its development mean.
    full = np.array(
        [rollout(o, seed(71000 + i // 4, 12), FULL)[0] for i, o in enumerate(objs)]
    )
    intended = np.median(full, axis=0)
    cfg = dict(
        splits=SPLITS,
        action_ranges=RANGES.tolist(),
        reference=REF.tolist(),
        novel=BANK[64:].tolist(),
        source_goals=srcgoals.tolist(),
        test_goals=target.tolist(),
        reference_goals=OLD.tolist(),
        full=FULL.tolist(),
        intended=intended.tolist(),
        encoder_size=[96, 96],
        encoder_frames=12,
    )
    pilot = dict(
        rollouts=flat.shape[0] * 128,
        wall_s=wall,
        contact_fraction=np.mean([r[1] for r in rows]),
        minimum_initial_clearance_mm=1000 * min(r[3] for r in rows),
        worst_group_p99_tilt_deg=max(r[2] for r in rows),
        endpoints_p05_p50_p95=np.percentile(
            flat.reshape(-1, 3), [5, 50, 95], axis=0
        ).tolist(),
        reexecuted_gain_mm=np.mean(gain),
        mean_absolute_repeat_change_mm=np.mean(tracked),
        wrong_ballast_winner_minus_correct_mm=np.mean(examples),
        gain_by_exterior=np.array(gain).reshape(len(rows), -1).mean(1).tolist(),
        precoverage_goal_pool_extrema=[target.min(0).tolist(), target.max(0).tolist()],
    )
    idx = np.unravel_index(
        np.abs(
            np.array(examples) - np.median(np.array(examples)[np.array(examples) > 0])
        ).argmin(),
        np.shape(examples),
    )
    i, t = idx
    pilot["matched_example"] = dict(
        exterior=SPLITS["dev"][i // 4],
        build=int(i % 4),
        goal=devgoals[t].tolist(),
        correct=int(costs[i, 0, t].argmin()),
        opposite=int(costs[i ^ 1, 0, t].argmin()),
        fresh_difference_mm=examples[i][t],
    )
    np.savez_compressed(DATA / "pilot.npz", poses=poses, goals=devgoals, full=full)
    (OUT / "pilot.json").write_text(json.dumps(pilot, indent=2))
    print(pilot, flush=True)
    assert (
        np.mean(gain) > np.mean(tracked)
        and pilot["contact_fraction"] > 0.95
        and pilot["minimum_initial_clearance_mm"] > 0
    )
    (OUT / "settings.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    p.connect(p.DIRECT)
    pilot()
