"""Frozen experiment design. All split assignments precede full-model evaluation."""
import itertools
import json
import os
from pathlib import Path
import numpy as np

BASE = Path(os.environ["AF_BASE"])
UPSTREAM = Path(os.environ["AF_UPSTREAM"])
DATA = BASE / "data"
PAPER = (40, 60)
HISTORICAL = list(itertools.product((20, 60, 100), repeat=2))
_rng = np.random.default_rng(24701130)
_used = {PAPER, *HISTORICAL}

def settings(n):
    new = []
    while len(new) < n:
        pair = tuple(map(int, _rng.integers(20, 101, size=2)))
        if pair not in _used:
            _used.add(pair)
            new.append(pair)
    return new

SOURCE = settings(16)
VALID = settings(4)
TEST = settings(10)
MATERIALS = [PAPER, *SOURCE, *VALID, *TEST, *HISTORICAL]
PAPER_EPOCHS, MATCH_EPOCHS = 400, 50
PAPER_N, MIXED_N, VALID_N = 1000, 256, 32

def atomic_json(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def key(pair):
    return f"e{pair[0]}_b{pair[1]}"

def split_manifest():
    return dict(paper=PAPER, source=SOURCE, validation=VALID, fresh_test=TEST,
                historical=HISTORICAL, paper_trajectories=PAPER_N, mixed_trajectories=MIXED_N,
                validation_trajectories=VALID_N, seed=24701130)
