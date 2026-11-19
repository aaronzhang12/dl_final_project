"""Select ridge and shared prior on validation; freeze choices before executing confirmations."""

import argparse
import csv
import gzip
import hashlib
import json
import time
import numpy as np
import torch
from physics import BANK, DATA, FULL, OUT, REF, SPLITS, loadcfg, metrics, objects
from surface import Surface, gnorm, anorm, kernel
from learn import models, grid, rgbfeat, measured, tensor, NAMES

PENALTIES = (0.1, 1.0, 4.0, 16.0)
BUDGETS = (0, 2, 5)
SHARED = ("surface", "empirical", "shared-net")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def goal_list():
    c = loadcfg()
    return np.array(c["test_goals"] + c["reference_goals"] + [c["intended"]])


class Setup:
    def __init__(self):
        self.nets = models()
        self.goals = goal_list()
        seq = json.loads((OUT / "practice.json").read_text())["sequence"]
        self.sg = np.array([s["goal"] for s in seq] + [self.goals[-1].tolist()])
        self.sa = np.array([REF[s["action"]] for s in seq] + [FULL])
        surface = Surface()
        self.q = surface.grid(self.goals, BANK)
        self.s = surface.grid(self.sg, self.sa)[np.arange(6), np.arange(6)]
        # A second shared prior uses exact source mean errors at the 64 reference nodes,
        # with a smooth interpolated correction away from them.
        goals = np.vstack([self.goals, self.sg])
        emp = []
        for g in SPLITS["train"]:
            with np.load(DATA / f"train-{g}.npz") as f:
                for obj, ep in zip(objects(g), f["endpoints"]):
                    emp.append(metrics(obj, ep[None, :64, :3], goals[:, None])[..., 0])
        exact = np.mean(emp, axis=0)
        delta = exact - surface.grid(goals, REF)[..., 0]
        k = kernel(anorm(REF), anorm(REF), 0.75)
        weights = np.linalg.solve(k + np.eye(64) * 1e-7, delta.T)
        self.eq = (
            self.q[..., 0]
            + (kernel(anorm(BANK), anorm(REF), 0.75) @ weights[:, : len(self.goals)]).T
        )
        self.es = self.s[:, 0] + np.diag(
            kernel(anorm(self.sa), anorm(REF), 0.75) @ weights[:, len(self.goals) :]
        )
        self.sf = tensor(np.column_stack([gnorm(self.sg), anorm(self.sa)]))

    @torch.inference_mode()
    def predictions(self, raw, b):
        ticks = {}
        qout = {}
        sout = {}
        qout["surface"] = np.broadcast_to(self.q[:, :, 0], (2, *self.q.shape[:2]))
        qout["empirical"] = np.broadcast_to(self.eq, qout["surface"].shape)
        sout.update(surface=self.s[:, 0], empirical=self.es)
        views = np.concatenate(
            [raw["views"][b], raw["support_views"][b], raw["probe_view"][b, None]]
        )
        v = tensor(rgbfeat(views))
        for name, net in self.nets.items():
            t = time.perf_counter()
            slot = int(name.startswith("full"))
            rgb = raw["clips"][b, 0, slot]
            c = tensor(rgbfeat(rgb))[None].expand(8, -1, -1)
            m = tensor(measured(rgb))[None].expand(8, -1)
            z = net.context(v, c, m)
            qout[name] = grid(
                net,
                z[:2],
                tensor(gnorm(self.goals)),
                tensor(anorm(BANK)),
                tensor(self.q[:, :, 0]),
            ).numpy()
            sout[name] = net(
                z[2:], self.sf[:, None, :], tensor(self.s[:, 0])[:, None]
            ).numpy()[:, 0]
            ticks[name] = time.perf_counter() - t
        return qout, sout, ticks


def corrected(prior, sprior, labels, design, setup, k, penalty, scalar=False):
    ix = list(range(k)) + ([5] if scalar else [])
    coef = np.zeros(4)
    if ix:
        mat = design[ix]
        coef = np.linalg.solve(
            mat.T @ mat + penalty * np.eye(4), mat.T @ (labels[ix] - sprior[ix])
        )
    return prior + (setup.q[:, :, 1:] @ coef)[None], coef


def decision(stage):
    setup = Setup()
    cal = stage == "val"
    if not cal:
        cfg = json.loads((OUT / "freeze.json").read_text())
    pen = PENALTIES if cal else [cfg["penalty"]]
    if not cal:
        for f, h in cfg["hashes"].items():
            assert sha(OUT / f) == h
    totals = {}
    timings = {}
    laws = []
    rankrecords = []
    # Keep selection input independent of query labels. Validation labels live in a separate file.
    for g in SPLITS[stage]:
        with np.load(DATA / f"{stage}-{g}.npz") as f:
            raw = {
                k: f[k]
                for k in (
                    "views",
                    "support_views",
                    "probe_view",
                    "clips",
                    "probes",
                    "support",
                )
            }
        if cal:
            with np.load(DATA / f"all512-val-{g}.npz") as f:
                outcomes = f["endpoints"]
        for b, obj in enumerate(objects(g)):
            q, s, timing = setup.predictions(raw, b)
            if not cal:
                np.save(DATA / f"shared-prior-{g}-{b}.npy", q[cfg["shared"]][0])
            for m, dt in timing.items():
                timings[m] = timings.get(m, 0) + dt
            poses = np.vstack([raw["support"][b, :, :3], raw["probes"][b, 0, 1, :3]])
            y = metrics(obj, poses, setup.sg)[:, 0]
            if cal:
                cost = metrics(obj, outcomes[b, None, :, :3], setup.goals[:, None])[
                    ..., 0
                ]
            methods = list(q) if cal else list(q) + ["full-error"]
            for m in methods:
                prior = cfg["shared"] if m == "full-error" else m
                for lam in pen:
                    for k in BUDGETS:
                        pred, coef = corrected(
                            q[prior],
                            s[prior],
                            y,
                            setup.s[:, 1:],
                            setup,
                            k,
                            lam,
                            m == "full-error",
                        )
                        for n in ((512,) if cal else (64, 512)):
                            choice = pred[:, :, :n].argmin(-1)
                            if cal:
                                key = (m, lam, k)
                                totals[key] = (
                                    totals.get(key, 0)
                                    + cost[np.arange(12), choice[0, :12]].mean()
                                )
                            else:
                                for r, t in np.ndindex(choice.shape):
                                    laws.append([g, b, r, t, m, k, n, choice[r, t]])
                        if (
                            not cal
                            and g in SPLITS["test"][:4]
                            and m in ("nudge-video", cfg["shared"])
                        ):
                            # Full 512-way ordering and absolute prior/final scores for example builds.
                            t = 0
                            order = np.argsort(pred[0, t], kind="stable")
                            rankrecords.append(
                                dict(
                                    exterior=g,
                                    build=b,
                                    method=m,
                                    budget=k,
                                    goal=t,
                                    practice_prediction=s[prior][:k].tolist(),
                                    practice_observed=y[:k].tolist(),
                                    coefficients=coef.tolist(),
                                    initial_mm=q[prior][0, t].tolist(),
                                    updated_mm=pred[0, t].tolist(),
                                    ranking=order.tolist(),
                                )
                            )
    if cal:

        def mean(keys):
            return float(
                np.mean([totals[key] for key in keys]) / (4 * len(SPLITS["val"]))
            )

        tune = {lam: mean([(m, lam, k) for m in NAMES for k in (2, 5)]) for lam in pen}
        lam = min(tune, key=tune.get)
        sh = {m: mean([(m, lam, k) for k in BUDGETS]) for m in SHARED}
        cfg = dict(
            penalty=lam,
            shared=min(sh, key=sh.get),
            ridge_validation=tune,
            shared_validation=sh,
            hashes={
                f: sha(OUT / f)
                for f in (
                    "settings.json",
                    "practice.json",
                    "surface.npz",
                    "models.zip",
                    "PROTOCOL.md",
                )
            },
        )
        validation = {str(k): {m: mean([(m, lam, k)]) for m in SHARED} for k in BUDGETS}
        (OUT / "validation-shared.json").write_text(json.dumps(validation, indent=2))
        (OUT / "freeze.json").write_text(json.dumps(cfg, indent=2))
        print(cfg, flush=True)
    else:
        with gzip.open(OUT / "choices.csv.gz", "wt") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "exterior",
                    "build",
                    "reset",
                    "goal",
                    "method",
                    "practice",
                    "bank",
                    "action",
                ]
            )
            w.writerows(laws)
        with gzip.open(OUT / "ranking-examples.json.gz", "wt") as f:
            json.dump(rankrecords, f, separators=(",", ":"))
        (OUT / "scoring-profile.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=("val", "test"))
    decision(a.parse_args().stage)
