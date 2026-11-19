"""Learn an eight-value code from two RGB probe clips and score executed pushes."""

import json
from itertools import product

import numpy as np
import torch
from torch import nn

from assets import D, BANK, HOLDOUT
from collect import jobs
from simulator import GOALS

torch.set_num_threads(2)
MODES = (
    "static",
    "endpoints",
    "tracked",
    "pooled",
    "ordered",
    "shuffled",
    "phase",
    "phase_shuffled",
)
SUBSETS = ("familiar_scans", "unseen_scans", "unseen_empty", "unseen_loose")


def prepare(bank="mixed"):
    from fixed_bank import fixed_jobs
    from pads import jobs as pad_jobs

    split_jobs, prefix, cutoff = {
        "mixed": (jobs, "build", 8),
        "fixed": (fixed_jobs, "fixed", 30),
        "pads": (pad_jobs, "pads", 60),
    }[bank]
    img, tr, ids, pos = [], [], [], []
    for scan, variant in split_jobs():
        data = np.load(BANK / f"{prefix}-{scan}-{variant}.npz")
        c = data["clips"]
        n, p, t, h, w, _ = c.shape
        # Same RGB features per frame, no contact, pose or command channels.
        reduced = c.reshape(n, p, t, 16, h // 16, 16, w // 16, 3).mean(
            (4, 6), dtype=np.float32
        )
        img.append(reduced.reshape(n, p, t, -1) / 128 - 1)
        pixel = c.astype(np.int16)
        mask = (pixel[..., 1] - pixel[..., 0] > 25) & (
            pixel[..., 2] - pixel[..., 0] > 35
        )
        mark = (pixel[..., 0] > 220) & (pixel[..., 2] < 150) & (pixel[..., 1] > 150)
        yy, xx = np.indices((h, w))

        def avg(mask, field):
            return (mask * field).sum((-1, -2)) / mask.sum((-1, -2)).clip(1)

        cx, cy = avg(mask, xx), avg(mask, yy)
        feat = np.stack(
            [
                cx,
                cy,
                avg(mark, xx) - cx,
                avg(mark, yy) - cy,
                np.sqrt((avg(mask, xx * xx) - cx**2).clip(0)),
                np.sqrt((avg(mask, yy * yy) - cy**2).clip(0)),
            ],
            -1,
        )
        # Summary statistics and signed motion at two predeclared phase boundaries.
        tr.append(
            np.concatenate(
                [
                    feat[:, :, 0],
                    feat[:, :, 5] - feat[:, :, 0],
                    feat[:, :, 10] - feat[:, :, 5],
                    feat[:, :, -1] - feat[:, :, 10],
                    feat.mean(2),
                    feat.std(2),
                ],
                -1,
            ).reshape(n, -1)
        )
        levels = {
            "fixed": product(range(2), [0], range(8)),
            "pads": product([0], [0], range(9)),
            "mixed": product(range(2), range(2), range(6)),
        }[bank]
        ids.extend((scan, variant, f, s, k) for f, s, k in levels)
        pos.append(data["poses"])
    x, tr, ids, pos = (
        np.concatenate(img),
        np.concatenate(tr),
        np.asarray(ids),
        np.concatenate(pos),
    )
    assert np.isfinite(pos).all() and np.isfinite(tr).all()
    src = ids[:, 1] < cutoff
    tr = (tr - tr[src].mean(0)) / tr[src].std(0).clip(0.1)
    return torch.from_numpy(x), torch.FloatTensor(tr), ids, pos, src


class Selector(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.frame = nn.Sequential(nn.Linear(768, 40), nn.LayerNorm(40), nn.GELU())
        self.seq = nn.GRU(40, 40, batch_first=True)
        if mode.startswith("local"):
            self.triplet = nn.Sequential(
                nn.Linear(120, 48), nn.GELU(), nn.Linear(48, 40)
            )
        d = {"tracked": 72, "endpoints": 160, "phase": 320, "phase_shuffled": 320}.get(
            mode, 80
        )
        self.code = nn.Sequential(nn.Linear(d, 56), nn.GELU(), nn.Linear(56, 8))
        self.head = nn.Sequential(
            nn.Linear(8, 96),
            nn.GELU(),
            nn.Linear(96, 96),
            nn.GELU(),
            nn.Linear(96, 24 * 4),
        )

    def encode(self, x):
        if self.mode == "tracked":
            return self.code(x)
        n, p, t, d = x.shape
        if self.mode == "static":
            x = x[:, :, :1]
        if self.mode == "endpoints":
            x = x[:, :, [0, -1]]
        v = self.frame(x).reshape(n * p, -1, 40)
        if "shuffled" in self.mode:
            order = torch.rand(v.shape[:2]).argsort(1)
            v = v.gather(1, order[:, :, None].expand_as(v))
        if self.mode.startswith("local"):
            if self.mode == "local_pooled":
                blocks = torch.cat([v, v, v], -1)
            else:
                blocks = torch.cat([v[:, :-2], v[:, 1:-1], v[:, 2:]], -1)
            v = self.triplet(blocks).mean(1)
        elif self.mode in ("ordered", "shuffled"):
            v = self.seq(v)[1][0]
        elif self.mode.startswith("phase"):
            v = torch.cat([chunk.mean(1) for chunk in v.tensor_split(4, dim=1)], dim=1)
        elif self.mode != "endpoints":
            v = v.mean(1)
        return self.code(v.reshape(n, -1))

    def forward(self, x):
        return self.head(self.encode(x)).reshape(-1, 24, 4)


def metric(p):
    delta = p[..., None, :, :2] - GOALS[:, None, :2]
    xy = np.linalg.norm(delta, axis=-1)
    wrap = abs(np.angle(np.exp(1j * (p[..., None, :, 2] - GOALS[:, None, 2]))))
    return np.hypot(1000 * xy, 100 * np.sin(wrap / 2)), (xy <= 0.020) & (
        wrap <= np.deg2rad(20)
    )


def evaluate(cost, success, pick):
    idx = pick[:, None, :, None]
    return np.stack(
        [np.take_along_axis(t, idx, -1)[..., 0].mean((1, 2)) for t in (cost, success)],
        -1,
    )


def splits(ids):
    new = np.isin(ids[:, 0], list(HOLDOUT))
    return dict(
        familiar_scans=~new,
        unseen_scans=new,
        unseen_empty=new & (ids[:, 4] == 0),
        unseen_loose=new & (ids[:, 4] >= 2),
    )


def summary(values, ids):
    return {k: values[v].mean(0).tolist() for k, v in splits(ids).items()}


def compare(values, ids):
    rep = {}
    for k, mask in splits(ids).items():
        group = np.array(
            [
                values[(ids[:, 0] == scan) & mask].mean(0)
                for scan in np.unique(ids[mask, 0])
            ]
        )
        boot = np.random.default_rng(901).choice(len(group), (4000, len(group)))
        rep[k] = {
            "mean": group.mean(0).tolist(),
            "by_scan": group.tolist(),
            "scan_boot_95": np.percentile(
                group[boot].mean(1), [2.5, 97.5], axis=0
            ).tolist(),
        }
    return rep


def fit_selector(mode, seed, train, target):
    torch.manual_seed(seed)
    model = Selector(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    for _ in range(100):
        for batch in torch.randperm(len(train)).split(48):
            opt.zero_grad()
            nn.functional.smooth_l1_loss(
                model(train[batch]), target[batch], beta=0.25
            ).backward()
            opt.step()
    return model


def training_target(poses):
    return torch.FloatTensor(
        np.stack(
            [
                (poses[..., 0] - 0.1) * 15,
                poses[..., 1] * 22,
                np.cos(poses[..., 2]),
                np.sin(poses[..., 2]),
            ],
            -1,
        ).mean(1)
    )


def pick_actions(pred):
    pose = np.stack(
        [
            0.1 + pred[..., 0] / 15,
            pred[..., 1] / 22,
            np.arctan2(pred[..., 3], pred[..., 2]),
        ],
        -1,
    )
    return metric(pose)[0].argmin(-1)


def run():
    x, track, ids, poses, src = prepare()
    test = ~src
    y = poses[src]
    target = training_target(y)
    ec, es = metric(poses[test])
    sc, _ = metric(y)
    eids = ids[test]
    common = sc.mean((0, 1)).argmin(-1)
    picks = {"shared": np.tile(common, (len(eids), 1))}
    vals = {"shared": evaluate(ec, es, picks["shared"])}
    oracle = np.take_along_axis(ec, ec[:, ::-1].argmin(-1)[..., None], -1)[..., 0]
    repeat_ok = np.take_along_axis(es, ec[:, ::-1].argmin(-1)[..., None], -1)[..., 0]
    vals["other_repeat"] = np.stack([oracle.mean((1, 2)), repeat_ok.mean((1, 2))], -1)
    results = {
        "metrics": ["pose_cost_mm", "success_fraction"],
        "selectors": {},
        "paired": {},
        "swaps": {},
        "readouts": {},
        "fixed_floor_contents": {},
    }
    test_idx = np.arange(len(eids))
    for mode in MODES:
        train, obs = (
            (track[src], track[test]) if mode == "tracked" else (x[src], x[test])
        )
        for seed in (31, 67):
            model = fit_selector(mode, seed, train, target)
            key = f"{mode}-{seed}"
            with torch.no_grad():
                # Integrate shuffle randomness for the equal-capacity order control.
                def encode(data):
                    return torch.cat([model.encode(b) for b in data.split(64)])

                ztrain = encode(train)
                z = encode(obs)
                pred = model.head(z).reshape(-1, 24, 4)
                if "shuffled" in mode:
                    pred = torch.stack(
                        [pred]
                        + [model.head(encode(obs)).reshape(-1, 24, 4) for _ in range(7)]
                    ).mean(0)
                pred = pred.numpy()
            picks[key] = pick_actions(pred)
            vals[key] = evaluate(ec, es, picks[key])
            if mode in ("ordered", "pooled", "phase"):
                # Every build uses the same table/support/content product ordering.
                flip_floor = (test_idx // 24) * 24 + (test_idx % 24 + 12) % 24
                flip_support = (test_idx // 12) * 12 + (test_idx % 12 + 6) % 12
                loose = eids[:, 4] >= 2
                swaps = {}
                for lab, idx, include in [
                    ("floor", flip_floor, np.ones(len(eids), bool)),
                    ("support", flip_support, np.ones(len(eids), bool)),
                    ("lining", test_idx ^ 1, loose),
                    (
                        "insert_shape",
                        np.where(eids[:, 4] < 4, test_idx + 2, test_idx - 2),
                        loose,
                    ),
                ]:
                    idx = np.where(include, idx, test_idx)
                    wrong = evaluate(ec, es, picks[key][idx]) - vals[key]
                    swaps[lab] = {
                        split: wrong[mask & include].mean(0).tolist()
                        for split, mask in splits(eids).items()
                        if (mask & include).any()
                    }
                results["swaps"][key] = swaps
                results["fixed_floor_contents"][key] = {
                    str(f): vals[key][
                        np.isin(eids[:, 0], list(HOLDOUT)) & (eids[:, 2] == f)
                    ]
                    .mean(0)
                    .tolist()
                    for f in (0, 1)
                }
                labels = [
                    ("table", ids[:, 2], np.ones(len(ids), bool)),
                    ("support", ids[:, 3], np.ones(len(ids), bool)),
                    ("empty_vs_bonded", ids[:, 4], ids[:, 4] < 2),
                    ("lining", ids[:, 4] % 2, ids[:, 4] >= 2),
                    ("insert_shape", ids[:, 4] >= 4, ids[:, 4] >= 2),
                ]
                scores = {}
                for name, label, include in labels:
                    a = ztrain.numpy()[include[src]]
                    b = z.numpy()
                    mean, sd = a.mean(0), a.std(0).clip(0.0001)
                    a = (a - mean) / sd
                    coef = np.linalg.solve(
                        a.T @ a + np.eye(8),
                        a.T @ (2 * label[src & include].astype(float) - 1),
                    )
                    good = ((b - mean) / sd @ coef > 0) == label[test]
                    scores[name] = {
                        k: float(good[v & include[test]].mean())
                        for k, v in splits(eids).items()
                        if (v & include[test]).any()
                    }
                results["readouts"][key] = scores
            print(key, summary(vals[key], eids)["unseen_scans"], flush=True)
    for seed in (31, 67):
        for a, b in [
            ("pooled", "ordered"),
            ("shuffled", "ordered"),
            ("pooled", "phase"),
            ("phase_shuffled", "phase"),
            ("static", "ordered"),
            ("tracked", "ordered"),
        ]:
            results["paired"][f"{a}_minus_{b}-{seed}"] = compare(
                vals[f"{a}-{seed}"] - vals[f"{b}-{seed}"], eids
            )
    results["selectors"] = {key: summary(v, eids) for key, v in vals.items()}
    np.savez_compressed(BANK / "choices.npz", ids=eids, **picks)
    (D / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
