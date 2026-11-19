"""A locked comparison of frame order to matching the complete unordered set."""

import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from assets import BANK, D, PAD_SCANS, FINAL_SCANS
from catalog import reference
from learn import evaluate
from pads import FIRST_NEW, setup
from pad_transfer import bank, metric, reduced, NEW
from simulator import execute


def tracks(frames):
    c = frames.astype(np.int16)
    r, g, b = np.moveaxis(c, -1, 0)
    obj = (g - r > 25) & (b - r > 35)
    marker = (r > 220) & (b < 150) & (g > 150)
    yy, xx = np.indices(obj.shape[-2:])

    def center(mask):
        n = mask.sum((-2, -1)).clip(1)
        return np.stack([(mask * v).sum((-2, -1)) / n for v in (xx, yy)], -1)

    xy = center(obj)
    rel = center(marker) - xy
    v = np.concatenate([xy, rel], -1)
    radius = np.sqrt(obj[:, :, 0].sum((-2, -1)) / np.pi)
    return torch.FloatTensor((v - v[:, :, :1]) / radius[:, :, None, None])


def distance(q, r, mode):
    # q [objects,1,probes,time,feature], r [objects,maps,probes,time,feature]
    if mode == "set":
        # Exact assignment permits a different permutation within each candidate and probe.
        n, k, p, t = r.shape[:4]
        grid = (
            torch.cdist(
                q.expand(-1, k, -1, -1, -1).reshape(-1, t, q.shape[-1]),
                r.reshape(-1, t, r.shape[-1]),
            )
            .square()
            .numpy()
        )
        total = np.array([m[linear_sum_assignment(m)].mean() for m in grid]).reshape(
            n, k, p
        )
        return torch.FloatTensor(total.mean(-1))
    if mode == "endpoints":
        q, r = q[:, :, :, -1:], r[:, :, :, -1:]
    if mode == "pooled":
        q, r = q.mean(3, keepdim=True), r.mean(3, keepdim=True)
    if mode == "phase":
        q, r = [
            torch.stack([k.mean(3) for k in v.tensor_split(4, dim=3)], 3)
            for v in (q, r)
        ]
    return (q - r).square().mean((2, 3, 4))


class MetricEncoder(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.frame = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 16))
        if mode in ("gru", "shuffled"):
            self.seq = nn.GRU(16, 16, batch_first=True)

    def forward(self, x):
        f = self.frame(x)
        if self.mode in ("gru", "shuffled"):
            shape = f.shape
            f = f.reshape(-1, shape[-2], 16)
            if self.mode == "shuffled":
                ind = torch.rand(f.shape[:2]).argsort(1)
                f = f.gather(1, ind[:, :, None].expand_as(f))
            return self.seq(f)[1][0].reshape(*shape[:-2], 1, 16)
        return f


def main():
    first = FIRST_NEW + len(PAD_SCANS)
    fresh = range(first, first + len(FINAL_SCANS))
    srcpairs = [(s, v) for s in range(FIRST_NEW) for v in range(40, 44)]
    testpairs = [(s, v) for s in fresh for v in (84, 85, 86, 87)]
    for pair in testpairs:
        bank(pair)
    reftrain = torch.stack(
        [tracks(reference(i, full=True, outcomes=False)[0]) for i in range(FIRST_NEW)]
    )
    refs = [reference(s, full=True) for s in fresh]
    refgray = torch.FloatTensor(np.stack([reduced(x[0]) for x in refs]))
    reftracks = torch.stack([tracks(r[0]) for r in refs])
    cost_ref = np.stack([x[1] for x in refs])
    train = torch.cat(
        [tracks(np.load(BANK / f"pads-{s}-{v}.npz")["clips"]) for s, v in srcpairs]
    )
    ts = np.repeat([s for s, v in srcpairs], 9)
    layouts = torch.arange(9).repeat(len(srcpairs))
    raw = [np.load(BANK / f"repeat-{s}-{v}.npz")["clips"] for s, v in testpairs]
    test = torch.cat([tracks(c) for c in raw])
    gray = torch.FloatTensor(np.concatenate([reduced(c) for c in raw]))
    group = np.repeat([s - first for s, v in testpairs], 9)
    truth = np.concatenate(
        [np.load(BANK / f"repeat-{s}-{v}.npz")["poses"] for s, v in testpairs]
    )
    actual, ok = metric(truth)
    report = {
        "metrics": ["pose_cost_mm", "success_fraction"],
        "selectors": {},
        "paired": {},
    }
    vals = {}
    frozen_picks = {}

    def record(name, picks):
        v = evaluate(actual, ok, picks)
        vals[name] = v
        frozen_picks[name] = picks.copy()
        report["selectors"][name] = {
            "all": v.mean(0).tolist(),
            **{
                str(first + s): v[group == s].mean(0).tolist() for s in np.unique(group)
            },
        }

    def select(name, dist):
        i = dist.argmin(1).numpy()
        record(name, cost_ref[group, i].argmin(-1))

    record("ignore_probes", cost_ref[group].mean(1).argmin(-1))
    grad = np.stack(
        [setup(s, v, layout)[2] for s, v in testpairs for layout in range(9)]
    )
    true = ((grad[:, None, :] - np.array(refs[0][2])[None]) ** 2).sum(-1).argmin(1)
    record("known_gradient", cost_ref[group, true].argmin(-1))
    for name, q, r in [
        ("rgb", gray - gray[:, :, :1], refgray - refgray[:, :, :, :1]),
        ("tracks", test, reftracks),
    ]:
        for mode in ("endpoints", "pooled", "set", "ordered"):
            select(f"{name}-{mode}", distance(q[:, None], r[group], mode))
    for mode in ("pooled", "phase", "ordered", "gru", "shuffled"):
        for seed in (31, 67):
            torch.manual_seed(seed)
            model = MetricEncoder(mode)
            opt = torch.optim.AdamW(model.parameters(), lr=0.002)
            for _ in range(100):
                for ix in torch.randperm(len(train)).split(48):
                    q = model(train[ix])
                    r = model(reftrain[ts[ix]])
                    ds = distance(q[:, None], r, mode)
                    loss = F.cross_entropy(-ds * 40, layouts[ix])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                ds = torch.stack(
                    [
                        distance(model(test)[:, None], model(reftracks)[group], mode)
                        for _ in range(8 if mode == "shuffled" else 1)
                    ]
                ).mean(0)
            select(f"learned-{mode}-{seed}", ds)
    for a, b in [("rgb-set", "rgb-ordered"), ("tracks-set", "tracks-ordered")] + [
        (f"learned-{a}-{s}", f"learned-{b}-{s}")
        for s in (31, 67)
        for a, b in [("pooled", "ordered"), ("pooled", "phase"), ("shuffled", "gru")]
    ]:
        v = vals[a] - vals[b]
        report["paired"][f"{a}_minus_{b}"] = {
            "all": v.mean(0).tolist(),
            **{
                str(first + s): v[group == s].mean(0).tolist() for s in np.unique(group)
            },
        }
    # Replay the entire action menu under two fresh perturbations at double the step rate.
    high = []
    for scan, v in testpairs:
        for layout in range(9):
            spec, mu, _, _ = setup(scan, v, layout)
            high.append(
                [
                    [
                        execute(
                            spec,
                            0,
                            1,
                            0,
                            cmd,
                            824031 + scan * 1000 + 10 * v + r,
                            rate=480,
                            pad_map=mu,
                        )[0]
                        for cmd in NEW
                    ]
                    for r in (0, 1)
                ]
            )
    hc, hs = metric(np.array(high))
    report["fresh_double_rate"] = {}
    for name, picks in frozen_picks.items():
        v = evaluate(hc, hs, picks)
        report["fresh_double_rate"][name] = {
            "all": v.mean(0).tolist(),
            **{
                str(first + s): v[group == s].mean(0).tolist() for s in np.unique(group)
            },
        }
    (D / "order-check.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
