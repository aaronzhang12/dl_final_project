"""Check isolation, score parity, trace scores and per-stage runtime from frozen artifacts."""

import json
import time
import gzip
import numpy as np
from physics import (
    BANK,
    DATA,
    FULL,
    HERE,
    OLD,
    OUT,
    RATE,
    REF,
    SPLITS,
    metrics,
    objects,
    p,
    rollout,
    seed,
)
from data import extra
from surface import Surface, anorm, gnorm
from learn import models, tensor, grid, rgbfeat, measured
from policies import goal_list


def main():
    import sys

    sys.path.insert(0, str(HERE.parent / "motion_v2"))
    from replay import error
    from bank import ACTIONS
    from collect import run
    import csv
    from hashlib import sha256

    cfg = json.loads((OUT / "freeze.json").read_text())
    assert all(
        sha256((OUT / f).read_bytes()).hexdigest() == digest
        for f, digest in cfg["hashes"].items()
    )
    sets = [set(v) for v in SPLITS.values()]
    assert all(x.isdisjoint(y) for i, x in enumerate(sets) for y in sets[i + 1 :])
    known = set(map(tuple, REF))
    for g in SPLITS["train"]:
        for b in range(4):
            known.update(map(tuple, extra(g, b)))
    assert len(known) == 64 + 256 * 64 and len(set(map(tuple, BANK))) == 512
    assert not known.intersection(map(tuple, BANK[64:]))
    p.connect(p.DIRECT)
    diffs = []
    repeat = []
    measurement_quality = [[], []]
    contacts = [[], []]
    reset_slots = set()
    for g in SPLITS["test"]:
        for slot in (20, 40, 41, 60, 61, 62, 63, 64, 90):
            reset = seed(g, slot)
            assert reset not in reset_slots
            reset_slots.add(reset)
        with np.load(DATA / f"test-{g}.npz") as observed:
            assert "endpoints" not in observed.files
            clips, probes = observed["clips"], observed["probes"][:, 0]
            np.testing.assert_array_equal(probes[:, 0, 3:7], probes[:, 1, 3:7])
        for b, obj in enumerate(objects(g)):
            for slot, mode in enumerate(("nudge", "stroke")):
                endpoint, _, meta = rollout(obj, seed(g, 20), FULL, mode, contact=True)
                np.testing.assert_array_equal(endpoint, probes[b, slot, :3])
                contacts[slot].append(meta["contact"])
                estimated = measured(clips[b, 0, slot]) * [100, 60, 90]
                errors = metrics(obj, endpoint, estimated)
                measurement_quality[slot].append(
                    [errors[1], errors[2] if obj[0] != 1 else np.nan]
                )
        o = objects(g)[0]
        with np.load(DATA / f"executed-{g}.npz") as f:
            row = f["query"][0]
        b, r, a = map(int, row[:3])
        pose = rollout(o, seed(g, 40 + r), BANK[a])[0]
        repeat.append(abs(pose - row[3:6]).max())
        for goal in OLD:
            v = error(o, pose * [0.001, 0.001, np.pi / 180], goal * [1, 1, np.pi / 180])
            diffs.append(abs(np.array(v) - metrics(o, pose, goal)[[0, 1, 3]]).max())
    assert max(diffs) < 1e-8 and max(repeat) < 1e-8
    # Verify the archive of the previous 16-command study after extracting the scene reset helper.
    legacy = HERE.parent / "zero_shot" / "executions.csv.gz"
    from bank import objects as old_objects

    prev = []
    with gzip.open(legacy, "rt") as f:
        for row in list(csv.DictReader(f))[::128]:
            g, b, a, s = (
                int(row[k]) for k in ("exterior", "build", "action", "task_seed")
            )
            pose = run(old_objects(g)[b], s, "parking", ACTIONS[a], rate=RATE)
            prev.append(
                np.max(
                    abs(
                        np.array(pose)
                        - [float(row[k]) for k in ("dx_m", "dy_m", "dyaw_rad")]
                    )
                )
            )
    assert max(prev) < 1e-10
    surf = Surface()
    phi = surf.grid(goal_list()[:1], BANK)[0, :, 1:]
    with gzip.open(OUT / "ranking-examples.json.gz", "rt") as f:
        traces = json.load(f)
    for ex in traces:
        y = np.array(ex["initial_mm"]) + phi @ ex["coefficients"]
        np.testing.assert_allclose(y, ex["updated_mm"], atol=2e-5)
        np.testing.assert_array_equal(np.argsort(y, kind="stable"), ex["ranking"])
    with np.load(DATA / f"test-{SPLITS['test'][0]}.npz") as f:
        view = tensor(rgbfeat(f["views"][0, 0:1]))
        clip = f["clips"][0, 0, 0]
    net = models()["nudge-video"]
    z = net.context(view, tensor(rgbfeat(clip))[None], tensor(measured(clip))[None])
    timing = {}
    for n in (64, 512):
        actions = tensor(anorm(BANK[:n]))
        goals = tensor(gnorm(goal_list()[:1]))
        base = tensor(surf.grid(goal_list()[:1], BANK[:n])[:, :, 0])
        for _ in range(10):
            grid(net, z, goals, actions, base)
        t = time.perf_counter()
        for _ in range(100):
            grid(net, z, goals, actions, base).argmin()
        timing[n] = (time.perf_counter() - t) * 10
    o = objects(SPLITS["dev"][0])[0]
    timers = {}
    for frames, size, trials in (
        (0, (96, 96), 40),
        (12, (96, 96), 20),
        (20, (960, 1080), 2),
    ):
        t = time.perf_counter()
        for j in range(trials):
            rollout(o, seed(71000, 21), FULL, size=size, frames=frames)
        timers[str((frames, size))] = (time.perf_counter() - t) / trials
    (OUT / "audit.json").write_text(
        json.dumps(
            dict(
                legacy_replays=len(prev),
                legacy_max_difference=max(prev),
                held_out_replays=len(repeat),
                max_discrepancy=max(repeat),
                metric_max_difference=max(diffs),
                trace_checks=len(traces),
                initial_contact_fraction=np.mean(contacts, axis=1).tolist(),
                rgb_translation_mm_and_heading_deg_mae=np.nanmean(
                    measurement_quality, axis=1
                ).tolist(),
                score_ms_per_decision=timing,
                full_push_wall_s_by_render=timers,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
