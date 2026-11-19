"""Collect pose endpoints. A test observation file contains no scored-task endpoint."""

import argparse
import time
import json
import numpy as np
from physics import (
    DATA,
    FULL,
    OUT,
    REF,
    SPLITS,
    commands,
    objects,
    parallel,
    rollout,
    seed,
)


def extra(g, b):
    return commands(64, 1000000 + 4 * g + b)


def store(name, **kwargs):
    DATA.mkdir(exist_ok=True, parents=True)
    f = DATA / (name + ".npz")
    tmp = f.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **kwargs)
    tmp.replace(f)


def endpoint(obj, s, a, mode="stroke", frames=0):
    pose, clips, m = rollout(obj, s, a, mode, frames=frames)
    return (
        np.r_[
            pose, m["start"], m["yaw"], m["final"], m["final_heading"], m["tilt_deg"]
        ],
        clips,
    )


def collect_row(job):
    split, g = job
    rows = []
    clips = []
    probes = []
    views = []
    support = []
    support_views = []
    for b, obj in enumerate(objects(g)):
        observed = []
        probe_ends = []
        for j in range(2 if split == "train" else 1):
            pair = []
            ends = []
            for kind, a in (("nudge", None), ("stroke", FULL)):
                end, rgb = endpoint(obj, seed(g, 20 + j), a, kind, 12)
                pair.append(rgb)
                ends.append(end)
            observed.append(pair)
            probe_ends.append(ends)
        clips.append(observed)
        probes.append(probe_ends)
        views.append([rollout(obj, seed(g, 40 + r), mode="view") for r in (0, 1)])
        if split in ("train", "val"):
            actions = np.vstack([REF, extra(g, b)]) if split == "train" else REF
            rows.append(
                [
                    endpoint(obj, seed(g, 40 + (i % 2 if split == "train" else 0)), a)[
                        0
                    ]
                    for i, a in enumerate(actions)
                ]
            )
        if split != "train":
            design = json.loads((OUT / "practice.json").read_text())
            support.append(
                [
                    endpoint(obj, seed(g, 60 + j), REF[t["action"]])[0]
                    for j, t in enumerate(design["sequence"])
                ]
            )
            support_views.append(
                [rollout(obj, seed(g, 60 + j), mode="view") for j in range(5)]
            )
    payload = dict(clips=clips, probes=probes, views=views)
    if rows:
        payload["endpoints"] = rows
    if support:
        payload.update(
            support=support,
            support_views=support_views,
            probe_view=[rollout(obj, seed(g, 20), mode="view") for obj in objects(g)],
        )
    store(f"{split}-{g}", **payload)


def collect(split):
    st = time.perf_counter()
    parallel(collect_row, [(split, g) for g in SPLITS[split]])
    (OUT / (split + "-profile.json")).write_text(
        json.dumps(
            dict(wall_s=time.perf_counter() - st, exteriors=len(SPLITS[split])),
            indent=2,
        )
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("split", choices=("train", "val", "test"))
    collect(a.parse_args().split)
