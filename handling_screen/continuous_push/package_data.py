"""Publish lossless per-execution arrays, RGB observations and a long-format endpoint ledger."""

import csv
import gzip
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from physics import BANK, DATA, FULL, OUT, REF, SPLITS, seed
from data import extra


def package():
    seq = json.loads((OUT / "practice.json").read_text())["sequence"]
    cols = [
        "split",
        "exterior",
        "build",
        "role",
        "reset_seed",
        "action_index",
        "fraction",
        "direction_deg",
        "stroke_mm",
        "duration_s",
        "dx_mm",
        "dy_mm",
        "dyaw_deg",
        "start_x_m",
        "start_y_m",
        "start_z_m",
        "start_yaw_rad",
        "final_x_m",
        "final_y_m",
        "final_z_m",
        "final_yaw_rad",
        "final_tilt_deg",
    ]
    with gzip.open(OUT / "rollouts.csv.gz", "wt", newline="") as f, ZipFile(
        OUT / "observations-and-executions.zip", "w", ZIP_DEFLATED, compresslevel=3
    ) as z:
        w = csv.writer(f)
        w.writerow(cols)
        for split in ("train", "val", "test"):
            for g in SPLITS[split]:
                path = DATA / f"{split}-{g}.npz"
                z.write(path, path.name)

                def row(b, role, slot, idx, cmd, end):
                    w.writerow([split, g, b, role, seed(g, slot), idx, *cmd, *end])

                with np.load(path) as d:
                    for b in range(4):
                        for j, pair in enumerate(d["probes"][b]):
                            row(b, "nudge", 20 + j, "", ["", 0, 45, 0.30], pair[0])
                            row(b, "full", 20 + j, "", FULL, pair[1])
                        if split in ("train", "val"):
                            actions = (
                                np.vstack([REF, extra(g, b)])
                                if split == "train"
                                else REF
                            )
                            for i, (a, e) in enumerate(zip(actions, d["endpoints"][b])):
                                row(
                                    b,
                                    "source",
                                    40 + (i % 2 if split == "train" else 0),
                                    i,
                                    a,
                                    e,
                                )
                        if split != "train":
                            for j, item in enumerate(seq):
                                i = item["action"]
                                row(
                                    b, "practice", 60 + j, i, REF[i], d["support"][b, j]
                                )
                path = DATA / f"all512-{split}-{g}.npz"
                if path.exists():
                    z.write(path, path.name)
                    with np.load(path) as d:
                        for b, poses in enumerate(d["endpoints"]):
                            for i, e in enumerate(poses):
                                row(
                                    b,
                                    "all512",
                                    40 if split == "val" else 90,
                                    i,
                                    BANK[i],
                                    e,
                                )
                if split == "test":
                    path = DATA / f"executed-{g}.npz"
                    z.write(path, path.name)
                    with np.load(path) as d:
                        for e in d["query"]:
                            b, r, i = map(int, e[:3])
                            row(b, "scored", 40 + r, i, BANK[i], e[3:])
                        for e in d["first"]:
                            b, i = map(int, e[:2])
                            row(b, "directed_first", 20, i, BANK[i], e[2:])
                    path = DATA / f"shared-check-{g}.npz"
                    z.write(path, path.name)
                    with np.load(path) as d:
                        eps, actions = d["endpoints"], d["actions"]
                        for b, r, j in np.ndindex(eps.shape[:3]):
                            i = actions[j]
                            row(b, "rehearsed_shared", 40 + r, i, BANK[i], eps[b, r, j])


if __name__ == "__main__":
    package()
