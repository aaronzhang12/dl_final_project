"""Physically execute the frozen policy choices; remeasure apparent diagnostic winners."""

import csv
import gzip
import json
import time
import numpy as np
from physics import BANK, DATA, OUT, SPLITS, loadcfg, metrics, objects, parallel, seed
from data import endpoint, store
from surface import Surface


def pack_choices():
    with gzip.open(OUT / "choices.csv.gz", "rt") as f:
        rows = csv.DictReader(f)
        commands = {g: set() for g in SPLITS["test"]}
        for row in rows:
            g, b, r, a = map(
                int, [row[x] for x in ("exterior", "build", "reset", "action")]
            )
            commands[g].add((b, r, a))
    return commands


def execute_case(arg):
    g, cmd = arg
    c = loadcfg()
    goals = np.array(c["test_goals"] + c["reference_goals"] + [c["intended"]])
    surface = Surface().grid(goals, BANK)[:, :, 1:]
    lam = json.loads((OUT / "freeze.json").read_text())["penalty"]
    objs = objects(g)
    extras = []
    first = []
    oracle = []
    for b, o in enumerate(objs):
        means = np.load(DATA / f"shared-prior-{g}-{b}.npy")
        # First try a shared task push for the requested goal. One scalar label is available on a miss.
        picks = means.argmin(1)
        attempts = {
            int(a): endpoint(o, seed(g, 20), BANK[a])[0] for a in np.unique(picks)
        }
        for a, v in attempts.items():
            first.append([b, a, *v])
        for j, a in enumerate(picks):
            y = metrics(o, attempts[int(a)][:3], goals[j])
            phi = surface[j, a]
            coef = phi * (y[0] - means[j, a]) / (phi @ phi + lam)
            second = int(np.argmin(means[j] + surface[j] @ coef))
            extras.append([b, j, a, second, int(y[-1])])
            if not y[-1]:
                for r in (0, 1):
                    cmd.add((b, r, second))
        if g in SPLITS["test"][:8]:
            with np.load(DATA / f"all512-test-{g}.npz") as d:
                ep = d["endpoints"][b]
            err = metrics(o, ep[None, :, :3], goals[:, None])[..., 0]
            for n in (64, 512):
                for j, a in enumerate(err[:, :n].argmin(1)):
                    oracle.append([b, j, n, a, err[j, a]])
                    for r in (0, 1):
                        cmd.add((b, r, int(a)))
    out = []
    for b, r, a in sorted(cmd):
        e = endpoint(objs[b], seed(g, 40 + r), BANK[a])[0]
        out.append([b, r, a, *e])
    store(f"executed-{g}", query=out, directed=extras, first=first, oracle=oracle)


def main():
    t = time.perf_counter()
    parallel(execute_case, pack_choices().items())
    (OUT / "execution-profile.json").write_text(
        json.dumps({"wall_s": time.perf_counter() - t})
    )


if __name__ == "__main__":
    main()
