"""Execute only the frozen choices. Share an execution when policies choose the same action."""

import csv
import gzip
import io
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import numpy as np
from bank import DATA, ART, RATE, ACTIONS, groups, objects, reset_seed, run, p


@contextmanager
def csv_output(name, header):
    with (ART / name).open("wb") as out, gzip.GzipFile(
        filename="", mode="wb", fileobj=out, mtime=0
    ) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            yield writer


def execute_group(item):
    g, choices = item
    rows = []
    for b, obj in enumerate(objects(g)):
        for r in (0, 1):
            seed = reset_seed(g, r, "task")
            for a in np.unique(choices[:, b, r]):
                pose = run(obj, seed, "parking", ACTIONS[a], rate=RATE)
                rows.append([g, b, r, int(a), seed, *pose])
    return rows


def execute():
    ids = groups("test")
    with np.load(DATA / "choices.npz") as f:
        names = f.files
        choices = np.stack([f[k].reshape(len(ids), 4, 2, 4) for k in names])
    assert choices.min() >= 0 and choices.max() < len(ACTIONS)
    with csv_output(
        "decisions.csv.gz", ["exterior", "build", "repeat", "goal", *names]
    ) as out:
        for gi, g in enumerate(ids):
            for b, r, goal in np.ndindex(4, 2, 4):
                out.writerow([g, b, r, goal, *choices[:, gi, b, r, goal]])
    with ProcessPoolExecutor(
        max_workers=6, initializer=p.connect, initargs=(p.DIRECT,)
    ) as pool:
        with csv_output(
            "executions.csv.gz",
            [
                "exterior",
                "build",
                "repeat",
                "action",
                "task_seed",
                "dx_m",
                "dy_m",
                "dyaw_rad",
            ],
        ) as out:
            for rows in pool.map(
                execute_group, zip(ids, choices.transpose(1, 0, 2, 3, 4))
            ):
                out.writerows(rows)
    print("Physical execution complete.", flush=True)


if __name__ == "__main__":
    execute()
