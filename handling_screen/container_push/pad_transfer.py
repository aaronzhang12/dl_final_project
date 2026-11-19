"""Does a probe-only representation survive independent resets, new commands and goals?"""

from itertools import product
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from assets import BANK, D, PAD_SCANS
from learn import Selector, prepare, training_target, evaluate
from pads import FIRST_NEW, setup
from simulator import ACTIONS, NUDGE, JOG, execute, render

rng = np.random.default_rng(339311)
q = np.column_stack([(rng.permutation(32) + rng.random(32)) / 32 for _ in range(4)])
NEW = np.array([-0.66, -0.35, 0.078, 0.19]) + q * [1.32, 0.70, 0.080, 0.43]
GOALS = np.array(list(product((0.092, 0.112), (-0.012, 0.012), np.deg2rad((-15, 15)))))


def bank(pair):
    scan, v = pair
    source = v < 60
    dst = BANK / f"repeat-{scan}-{v}.npz"
    if dst.exists():
        return
    clips, pos = [], []
    for layout in range(9):
        spec, mu, _, span = setup(scan, v, layout)
        seed = scan * 1000 + v * 10
        clip = []
        for j, cmd in enumerate((NUDGE, JOG)):
            _, frames = execute(
                spec,
                0,
                1,
                0,
                cmd,
                447200 + seed + j,
                jog=j == 1,
                capture=True,
                pad_map=mu,
            )
            clip.append([np.array(render(spec, state, span=span)) for state in frames])
        clips.append(clip)
        if not source:
            pos.append(
                [
                    [
                        execute(spec, 0, 1, 0, cmd, 461000 + seed + r, pad_map=mu)[0]
                        for cmd in NEW
                    ]
                    for r in range(2)
                ]
            )
    np.savez_compressed(dst, clips=np.uint8(clips), poses=pos)


def reduced(x):
    n, p, t, h, w, c = x.shape
    return (
        x.reshape(n, p, t, 16, h // 16, 16, w // 16, c)
        .mean((4, 6), dtype=np.float32)
        .reshape(n, p, t, -1)
        / 128
        - 1
    )


def metric(p):
    xy = np.linalg.norm(p[..., None, :, :2] - GOALS[:, None, :2], axis=-1)
    angle = abs(np.angle(np.exp(1j * (p[..., None, :, 2] - GOALS[:, None, 2]))))
    return np.hypot(1000 * xy, 100 * np.sin(angle / 2)), (xy <= 0.020) & (
        angle <= np.deg2rad(20)
    )


def train_code(mode, seed, a, b):
    torch.manual_seed(seed)
    enc = Selector(mode)
    opt = torch.optim.AdamW(enc.parameters(), lr=0.0015)
    # Each nine-way retrieval problem contains only one exterior, mass and scan.
    # Randomizing source-view direction avoids privileging one set of reset seeds.
    truth = torch.arange(9)
    for epoch in range(80):
        for group in torch.randperm(len(a) // 9).split(5):
            ix = (group[:, None] * 9 + truth).flatten()
            left, right = (a, b) if epoch % 2 == 0 else (b, a)
            u = F.normalize(enc.encode(left[ix]), dim=1).reshape(-1, 9, 8)
            v = F.normalize(enc.encode(right[ix]), dim=1).reshape(-1, 9, 8)
            score = (u @ v.transpose(1, 2)) / 0.10
            target = truth.repeat(len(group))
            loss = (
                F.cross_entropy(score.flatten(0, 1), target)
                + F.cross_entropy(score.transpose(1, 2).reshape(-1, 9), target)
            ) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
    return enc.eval()


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.still = nn.Sequential(
            nn.Linear(768, 40), nn.LayerNorm(40), nn.GELU(), nn.Linear(40, 12)
        )
        self.reg = nn.Sequential(
            nn.Linear(24, 96), nn.GELU(), nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 4)
        )

    def forward(self, x, z, a):
        u = torch.cat((self.still(x), z), -1)
        return self.reg(
            torch.cat(
                (u[:, None].expand(-1, len(a), -1), a[None].expand(len(x), -1, -1)), -1
            )
        )


def collect_and_score():
    source = [(s, v) for s in range(FIRST_NEW) for v in range(40, 44)]
    target = [
        (s, v)
        for s in range(FIRST_NEW + len(PAD_SCANS))
        for v in ((71, 72, 73) if s >= FIRST_NEW else (71,))
    ]
    for pair in source + target:
        bank(pair)
    x, _, _, p, src = prepare("pads")
    a = x[src]
    y = training_target(p[src])

    def read(pairs, key):
        arrays = []
        for s, v in pairs:
            arr = np.load(BANK / f"repeat-{s}-{v}.npz")[key]
            arrays.append(reduced(arr) if key == "clips" else arr)
        return np.concatenate(arrays)

    b = torch.from_numpy(read(source, "clips"))
    test = torch.from_numpy(read(target, "clips"))
    truth = read(target, "poses")
    costs, success = metric(truth)

    def actions(act):
        return torch.FloatTensor((act - ACTIONS.mean(0)) / ACTIONS.std(0))

    act, qa = actions(ACTIONS), actions(NEW)
    idx = np.repeat([s for s, v in target], 9)
    masks = {
        "new_build": idx < FIRST_NEW,
        "unseen_scan": idx >= FIRST_NEW,
        **{str(s): idx == s for s in np.unique(idx[idx >= FIRST_NEW])},
    }

    def summary(values):
        return {k: values[m].mean(0).tolist() for k, m in masks.items()}

    vals = {}
    report = {
        "metrics": ["pose_cost_mm", "success_fraction"],
        "paired": {},
        "source_repeat_retrieval": {},
    }
    opposite = costs[:, ::-1].argmin(-1)[..., None]
    vals["other_repeat"] = np.stack(
        [
            np.take_along_axis(v, opposite, -1)[..., 0].mean((1, 2))
            for v in (costs, success)
        ],
        -1,
    )
    for mode in ("static", "pooled", "ordered", "shuffled"):
        for seed in (31, 67):
            key = f"{mode}-{seed}"
            if mode == "static":
                zs, ze = torch.zeros(len(a), 8), torch.zeros(len(test), 8)
            else:
                enc = train_code(mode, seed, a, b)
                with torch.no_grad():

                    def code(t):
                        return torch.cat([enc.encode(z) for z in t.split(64)])

                    def embed(t):
                        return torch.stack(
                            [code(t) for _ in range(8 if mode == "shuffled" else 1)]
                        ).mean(0)

                    z1, z2 = embed(a), embed(b)
                    ze = embed(test)
                    sim = F.normalize(z1, dim=1).reshape(-1, 9, 8) @ F.normalize(
                        z2, dim=1
                    ).reshape(-1, 9, 8).transpose(1, 2)
                    report["source_repeat_retrieval"][key] = float(
                        (sim.argmax(-1) == torch.arange(9)).float().mean()
                    )
                    zs = (z1 + z2) / 2
                    center, sd = zs.mean(0), zs.std(0).clamp(min=0.02)
                    zs, ze = (zs - center) / sd, (ze - center) / sd
            torch.manual_seed(seed)
            head = Head()
            opt = torch.optim.AdamW(head.parameters(), lr=0.001)
            for _ in range(150):
                for rows in torch.randperm(len(a)).split(48):
                    opt.zero_grad()
                    F.smooth_l1_loss(
                        head(a[rows, 0, 0], zs[rows], act), y[rows], beta=0.25
                    ).backward()
                    opt.step()
            with torch.no_grad():
                pred = head(test[:, 0, 0], ze, qa).numpy()
            pose = np.stack(
                [
                    0.1 + pred[..., 0] / 15,
                    pred[..., 1] / 22,
                    np.arctan2(pred[..., 3], pred[..., 2]),
                ],
                -1,
            )
            picks = metric(pose)[0].argmin(-1)
            vals[key] = evaluate(costs, success, picks)
            print(key, summary(vals[key]), flush=True)
    for seed in (31, 67):
        for first in ("static", "pooled", "shuffled"):
            report["paired"][f"{first}_minus_ordered-{seed}"] = summary(
                vals[f"{first}-{seed}"] - vals[f"ordered-{seed}"]
            )
    report["selectors"] = {k: summary(v) for k, v in vals.items()}
    (D / "pad-transfer.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    collect_and_score()
