"""Measure every candidate once on a designated diagnostic start."""

import sys
from physics import BANK, SPLITS, objects, parallel, seed
from data import endpoint, store


def one(item):
    split, g = item
    reset = seed(g, 40 if split == "val" else 90)
    rows = [[endpoint(o, reset, a)[0] for a in BANK] for o in objects(g)]
    store(f"all512-{split}-{g}", endpoints=rows)


if __name__ == "__main__":
    split = sys.argv[1]
    ids = SPLITS["val"] if split == "val" else SPLITS["test"][:8]
    parallel(one, [(split, g) for g in ids])
