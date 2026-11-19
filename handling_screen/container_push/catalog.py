"""Condition a common, nominal CAD planner on probe videos recorded from new builds."""

import json
import numpy as np
import torch
from assets import BANK, D, PAD_SCANS
from pads import FIRST_NEW
from simulator import SHAPES, build, execute, render, NUDGE, JOG
from pad_transfer import NEW, metric, reduced, train_code
from learn import prepare, evaluate


def reference(scan, full=False, outcomes=True):
    spec = list(build(scan, 0))
    scale = spec[1]
    spec[1] = 1.0
    spec[2] = spec[2] / scale
    spec[3] = spec[3] / scale
    spec[4] = 0.2
    span = max(0.34, SHAPES[scan]["sprite_span_m"] + 0.15)
    poses, clips, axes = [], [], []
    for i in range(9):
        theta = (i - 1) * np.pi / 4
        gx, gy = (0.65 if i else 0) * np.array([np.cos(theta), np.sin(theta)])
        mu = 0.36 * (1 + np.array([gx, -gx, gy, -gy]))
        axes.append([gx, gy])
        vids = []
        for j, cmd in enumerate((NUDGE, JOG)):
            _, f = execute(
                spec,
                0,
                1,
                0,
                cmd,
                716300 + scan * 11 + j,
                jog=j == 1,
                capture=True,
                pad_map=mu,
            )
            vids.append([np.array(render(spec, state, span=span)) for state in f])
        clips.append(vids)
        if outcomes:
            poses.append(
                [
                    [
                        execute(spec, 0, 1, 0, cmd, 832442 + scan * 11 + r, pad_map=mu)[
                            0
                        ]
                        for cmd in NEW
                    ]
                    for r in (0, 1)
                ]
            )
    frames = np.uint8(clips)
    return (
        (frames if full else reduced(frames)),
        (metric(np.asarray(poses))[0].mean(1) if outcomes else None),
        axes,
    )


def main():
    x, _, _, _, src = prepare("pads")
    srcpairs = [(s, v) for s in range(FIRST_NEW) for v in range(40, 44)]
    second = torch.from_numpy(
        np.concatenate(
            [
                reduced(np.load(BANK / f"repeat-{s}-{v}.npz")["clips"])
                for s, v in srcpairs
            ]
        )
    )
    target = [
        (s, v)
        for s in range(FIRST_NEW, FIRST_NEW + len(PAD_SCANS))
        for v in (71, 72, 73)
    ]
    rgb = torch.from_numpy(
        np.concatenate(
            [reduced(np.load(BANK / f"repeat-{s}-{v}.npz")["clips"]) for s, v in target]
        )
    )
    poses = np.concatenate(
        [np.load(BANK / f"repeat-{s}-{v}.npz")["poses"] for s, v in target]
    )
    ec, es = metric(poses)
    refs = [reference(s) for s in range(FIRST_NEW, FIRST_NEW + len(PAD_SCANS))]
    ref = torch.FloatTensor(np.concatenate([r[0] for r in refs]))
    predicted = np.stack([r[1] for r in refs])
    group = np.repeat([s - FIRST_NEW for s, v in target], 9)
    cost = predicted[group]
    report = {}

    def record(name, picks):
        obs = evaluate(ec, es, picks)
        report[name] = {
            "all": obs.mean(0).tolist(),
            **{
                str(s + FIRST_NEW): obs[group == s].mean(0).tolist()
                for s in np.unique(group)
            },
        }

    record("ignore_probes", cost.mean(1).argmin(-1))
    record("assume_uniform", cost[:, 0].argmin(-1))
    from pads import setup

    traits = np.stack([setup(s, v, i)[2] for s, v in target for i in range(9)])
    true = np.argmin(
        ((traits[:, None] - np.array(refs[0][2])[None]) ** 2).sum(-1), axis=1
    )
    rows = np.arange(len(cost))
    record("known_gradient", cost[rows, true].argmin(-1))

    def match(name, query, bank):
        bank = bank.reshape(3, 9, -1)[group]
        err = (query.reshape(len(query), 1, -1) - bank).square().mean(-1)
        inferred = err.argmin(-1).numpy()
        record(name, cost[rows, inferred].argmin(-1))
        report[name]["within_one_reference_step_nonuniform"] = float(
            np.mean(
                (
                    (inferred[true != 0] != 0)
                    & (
                        np.minimum(
                            abs(inferred[true != 0] - true[true != 0]),
                            8 - abs(inferred[true != 0] - true[true != 0]),
                        )
                        <= 1
                    )
                )
            )
        )

    def simple(t, mode):
        movement = t - t[:, :, :1]
        if mode == "endpoints":
            return movement[:, :, -1]
        if mode == "pooled":
            return movement.mean(2)
        return movement

    for mode in ("endpoints", "pooled", "ordered"):
        match("raw_" + mode, simple(rgb, mode), simple(ref, mode))
    for mode in ("pooled", "ordered", "shuffled"):
        for seed in (31, 67):
            enc = train_code(mode, seed, x[src], second)
            with torch.no_grad():

                def encode(t):
                    return torch.stack(
                        [
                            torch.cat([enc.encode(b) for b in t.split(64)])
                            for _ in range(8 if mode == "shuffled" else 1)
                        ]
                    ).mean(0)

                match(f"code_{mode}-{seed}", encode(rgb), encode(ref))
    (D / "catalog.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
