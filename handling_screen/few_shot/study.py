"""Frozen source design, isolated target practice, action selection and query execution."""

import argparse
import csv
import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ZERO = HERE.parent / "zero_shot"
sys.path.insert(0, str(ZERO))
from bank import (  # noqa: E402
    ACTIONS,
    FAMILIES,
    RATE,
    groups,
    objects,
    p,
    run,
    score,
)

OUT = Path(os.getenv("PUSH_FEW_RUN", HERE)).resolve()
CACHE = OUT / "cache" if OUT != HERE else HERE.parent / "data" / "few-shot-v1"
SOURCE = Path(os.getenv("PUSH_FEW_SOURCE", HERE.parent / "data" / "zero-shot-v1"))
IDS = [g for g in range(30000, 30200) if g % 5 in FAMILIES]
METHODS = ("shared", "image", "ordered-nudge", "ordered-both")
BUDGETS = (0, 2, 5)
SEEDS = (31, 67)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def design():
    tables = []
    for g in groups("train"):
        with np.load(SOURCE / "train" / f"{g}.npz") as f:
            ends = f["poses"].reshape(4, 2, 16, 3)
            tables.extend(score(o, e)[..., 0] for o, e in zip(objects(g), ends))
    errors = np.asarray(tables)
    mean_build = errors.mean(1).reshape(-1, 64)
    shared = mean_build.mean(0)
    _, sv, axes = np.linalg.svd(mean_build - shared, full_matrices=False)
    basis = axes[:4].T * (sv[:4] / np.sqrt(len(mean_build) - 1))
    for col in basis.T:
        col *= np.sign(col[np.argmax(abs(col))])
    penalty = max(1.0, np.mean((errors[:, 0] - errors[:, 1]) ** 2) / 2)
    info = penalty * np.eye(4)
    sequence = []
    for i in range(5):
        variance = (basis * np.linalg.solve(info, basis.T).T).sum(1)
        for j in range(64):
            goal, a = divmod(j, 16)
            if a in [x[1] for x in sequence] or (
                i < 4 and goal in [x[0] for x in sequence]
            ):
                variance[j] = -np.inf
            if i == 1:
                first = ACTIONS[sequence[0][1]]
                act = ACTIONS[a]
                if first[0] * act[0] > 0 or first[1] == act[1] or first[2] == act[2]:
                    variance[j] = -np.inf
        assert np.isfinite(variance).any()
        row = int(variance.argmax())
        sequence.append(divmod(row, 16))
        info += np.outer(basis[row], basis[row])
    published = json.loads((ZERO / "freeze.json").read_text())
    assert shared.reshape(4, 16).argmin(1).tolist() == published["shared_actions"]
    weights = {
        f"{m}_{s}": published["checkpoints"][f"{m}_{s}"]["sha256"]
        for m in METHODS[1:]
        for s in SEEDS
    }
    doc = dict(
        protocol=sha(HERE / "PROTOCOL.md"),
        sequence=sequence,
        ridge_mm2=penalty,
        shared_mm=shared.reshape(4, 16).tolist(),
        basis_mm=basis.reshape(4, 16, 4).tolist(),
        weights=weights,
        source_exteriors=groups("train"),
        confirmation_exteriors=IDS,
    )
    (OUT / "design.json").write_text(json.dumps(doc, indent=2) + "\n")
    print("Source design frozen", sequence, "ridge", penalty, flush=True)


def plan():
    file = OUT / "design.json"
    if not file.exists():
        file = HERE / "design.json"
    doc = json.loads(file.read_text())
    assert (
        doc["protocol"] == sha(HERE / "PROTOCOL.md")
        and doc["confirmation_exteriors"] == IDS
    )
    assert set(IDS).isdisjoint(
        set.union(*(set(groups(k)) for k in ("train", "validation", "test")))
    )
    return doc


def seed(g, slot):
    # Slots 0,1 probes; 2..6 practice; 7,8 query. Same slot across matched builds.
    return 90_000_000 + 16 * g + slot


def observe(g):
    seq = plan()["sequence"]
    directory = CACHE / "observations"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{g}.npz"
    clips, views, errors = [], [], []
    for obj in objects(g):
        clips.append(
            [
                run(obj, seed(g, j), kind, 0, rate=RATE)
                for j, kind in enumerate(("nudge", "pulse"))
            ]
        )
        views.append(
            [run(obj, seed(g, j), "initial_view", 0, rate=RATE) for j in range(2, 9)]
        )
        labels = []
        for i, (goal, a) in enumerate(seq):
            pose = run(obj, seed(g, i + 2), "parking", ACTIONS[a], rate=RATE)
            labels.append(score(obj, np.asarray([pose]))[goal, 0, 0])
        errors.append(labels)
    np.savez_compressed(
        path, clips=np.asarray(clips), views=np.asarray(views), practice_mm=errors
    )


def feature_scores(g, nets, shared):
    import torch
    from model import pixels

    with np.load(CACHE / "observations" / f"{g}.npz") as f:
        c = pixels(f["clips"]).repeat_interleave(7, dim=0)
        views = f["views"].reshape(28, 1, 1, 64, 64, 3)
        v = pixels(views)[:, 0, 0]
        labels = f["practice_mm"]
    priors = {"shared": np.broadcast_to(shared, (4, 7, 4, 16))}
    with torch.inference_mode():
        for name, net in nets.items():
            y = net((c, v, None), torch.arange(28), torch.arange(4).expand(28, -1))
            priors[name] = (60 * y).numpy().reshape(4, 7, 4, 16)
    return priors, labels


def adapt(prior, labels, sequence, basis, penalty, k):
    """One ridge fit per build, using only scalar support labels and support predictions."""
    query = prior[:, 5:]
    if k == 0:
        return query.argmin(-1)
    g, a = sequence[:k].T
    features = basis[g, a]
    residual = labels[:, :k] - prior[:, np.arange(k), g, a]
    coef = np.linalg.solve(
        features.T @ features + penalty * np.eye(4), features.T @ residual.T
    )
    correction = np.einsum("gaf,fb->bga", basis, coef)
    return (query + correction[:, None]).argmin(-1)


def choose():
    import torch
    from model import Selector

    cfg = plan()
    nets = {}
    with ZipFile(ZERO / "weights.zip") as archive:
        for m in METHODS[1:]:
            for s in SEEDS:
                name = f"{m}_{s}"
                b = archive.read(name + ".pt")
                assert hashlib.sha256(b).hexdigest() == cfg["weights"][name]
                net = Selector(m)
                net.load_state_dict(torch.load(BytesIO(b), weights_only=True))
                nets[name] = net.requires_grad_(False).eval()
    seq = np.asarray(cfg["sequence"])
    with gzip.open(OUT / "choices.csv.gz", "wt", newline="") as cf, gzip.open(
        OUT / "practice.csv.gz", "wt", newline=""
    ) as pf:
        cw, pw = csv.writer(cf), csv.writer(pf)
        cw.writerow(
            [
                "exterior",
                "build",
                "query",
                "goal",
                "method",
                "training_seed",
                "practice",
                "action",
            ]
        )
        pw.writerow(
            [
                "exterior",
                "build",
                "practice_index",
                "reset_seed",
                "goal",
                "action",
                "error_mm",
            ]
        )
        for ext in IDS:
            priors, labels = feature_scores(ext, nets, np.asarray(cfg["shared_mm"]))
            for b, i in np.ndindex(4, 5):
                pw.writerow([ext, b, i + 1, seed(ext, i + 2), *seq[i], labels[b, i]])
            for name, prior in priors.items():
                method, _, s = name.partition("_")
                for k in BUDGETS:
                    chosen = adapt(
                        prior,
                        labels,
                        seq,
                        np.asarray(cfg["basis_mm"]),
                        cfg["ridge_mm2"],
                        k,
                    )
                    for b, q, t in np.ndindex(chosen.shape):
                        cw.writerow([ext, b, q, t, method, s or 0, k, chosen[b, q, t]])


def execute_one(item):
    ext, commands = item
    builds = objects(ext)
    records = []
    for b, q, a in sorted(commands):
        start = seed(ext, 7 + q)
        pose = run(builds[b], start, "parking", ACTIONS[a], rate=RATE)
        records.append([ext, b, q, a, start, *pose])
    return records


def execute():
    commands = {ext: set() for ext in IDS}
    with gzip.open(OUT / "choices.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            commands[int(row["exterior"])].add(
                tuple(int(row[key]) for key in ("build", "query", "action"))
            )
    with ProcessPoolExecutor(
        6, initializer=p.connect, initargs=(p.DIRECT,)
    ) as pool, gzip.open(OUT / "executions.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "exterior",
                "build",
                "query",
                "action",
                "reset_seed",
                "dx_m",
                "dy_m",
                "dyaw_rad",
            ]
        )
        for rows in pool.map(execute_one, commands.items()):
            writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("design", "observe", "choose", "execute"))
    stage = ap.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "design":
        design()
    elif stage == "observe":
        plan()
        with ProcessPoolExecutor(
            6, initializer=p.connect, initargs=(p.DIRECT,)
        ) as pool:
            list(pool.map(observe, IDS))
    elif stage == "choose":
        choose()
    else:
        execute()
