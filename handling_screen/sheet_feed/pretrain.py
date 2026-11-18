"""Learn material response codes from one physical observation predicting another."""

import json
import sys
import numpy as np
from sheet import D, BANK, blanks, execute, camera


def collect():
    p, ids = blanks(range(3001, 3129))
    # The probe never contacts the guide. Friction twins have identical probe physics.
    p, ids = p[ids % 2 == 0], ids[ids % 2 == 0]
    clips = []
    for prop, idx in zip(p, ids):
        row = []
        for j, kind in enumerate(("sag", "flick")):
            _, fr = execute(
                prop, [0, 0, 0.65], idx // 4 * 3 + 45007 + j, probe=kind, capture=True
            )
            row.append([camera(f) for f in fr])
        clips.append(row)
    np.savez_compressed(BANK / "unlabeled.npz", clips=clips)


def fit():
    import copy
    import torch
    from torch import nn
    from torch.nn import functional as F
    from evaluate import inputs, targets

    torch.set_num_threads(2)
    src, ev = [np.load(BANK / f"{k}.npz") for k in ("source", "library")]
    x, _ = inputs(src)
    xe, _ = inputs(ev)
    u, _ = inputs(np.load(BANK / "unlabeled.npz"))
    # Target is a fixed linear projection of RGB changes at 9 times. Fit the
    # projection using only source probe frames, never any execution labels.
    delta = (u - u[:, :, :1])[:, :, ::2].contiguous()
    flat = delta.reshape(-1, delta.shape[-1])
    torch.manual_seed(504)
    _, _, V = torch.pca_lowrank(flat, q=24, niter=3)
    target = delta @ V[:, :16]
    target = target / target.std((0, 1, 2)).clamp(min=0.025)
    target = target.reshape(len(u), 2, -1)
    y = torch.FloatTensor(targets(src["poses"]).mean(1))
    tr = src["props"][:, 4]
    truth = ev["props"][:, 4]
    intermediate = np.isin(np.arange(len(xe)) % 8, [2, 3, 4, 5])

    class Encoder(nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.frame = nn.Sequential(nn.Linear(1800, 40), nn.LayerNorm(40), nn.GELU())
            self.gru = nn.GRU(40, 40, batch_first=True)
            self.latent = nn.Linear(40, 8)
            self.mode = mode

        def forward(self, clips):
            n, p, t, d = clips.shape
            frames = self.frame(clips.reshape(n * p, t, d))
            features = (
                frames.mean(1) if self.mode == "pooled" else self.gru(frames)[1][0]
            )
            return self.latent(features).reshape(n, p, 8)

    out = {}
    for seed in (31, 67):
        for mode in ("pooled", "ordered"):
            for pre in (False, True):
                torch.manual_seed(seed)
                base = Encoder(mode)
                if pre:
                    decoder = nn.ModuleList(
                        [
                            nn.Sequential(
                                nn.Linear(8, 64),
                                nn.GELU(),
                                nn.Linear(64, target.shape[-1]),
                            )
                            for j in range(2)
                        ]
                    )
                    opt = torch.optim.AdamW(
                        [*base.parameters(), *decoder.parameters()], lr=0.001
                    )
                    for ep in range(120):
                        for i in torch.randperm(len(u)).split(32):
                            z = base(u[i])
                            loss = sum(
                                F.mse_loss(decoder[j](z[:, j]), target[i, 1 - j])
                                for j in (0, 1)
                            ) + 0.05 * F.mse_loss(z[:, 0], z[:, 1])
                            opt.zero_grad()
                            loss.backward()
                            opt.step()
                for budget in (8, 36):
                    torch.manual_seed(seed)
                    enc = copy.deepcopy(base)
                    head = nn.Sequential(
                        nn.Linear(8, 64), nn.GELU(), nn.Linear(64, y.shape[1])
                    )
                    params = (
                        list(head.parameters())
                        if pre
                        else [*head.parameters(), *enc.parameters()]
                    )
                    opt = torch.optim.AdamW(params, lr=0.002)
                    n = budget * 3
                    if pre:
                        with torch.no_grad():
                            codes = enc(x[:n]).mean(1)
                    for ep in range(130):
                        for i in torch.randperm(n).split(min(27, n)):
                            z = codes[i] if pre else enc(x[i]).mean(1)
                            loss = F.mse_loss(head(z), y[i])
                            opt.zero_grad()
                            loss.backward()
                            opt.step()
                    with torch.no_grad():
                        a = enc(x[:n]).mean(1).numpy()
                        z = enc(xe).mean(1)
                        idx = head(z).argmax(-1).numpy()
                        b = z.numpy()
                    # Physical labels appear only in this post-hoc linear readout.
                    mean, std = a.mean(0), np.maximum(0.001, a.std(0))
                    X = np.column_stack([(a - mean) / std, np.ones(n)])
                    E = np.column_stack([(b - mean) / std, np.ones(len(b))])
                    beta = np.linalg.solve(X.T @ X + np.eye(9), X.T @ np.log(tr[:n]))
                    label = E @ beta
                    match = label.reshape(-1, 4, 2)
                    correct = float(np.mean(match[:, 2] > match[:, 1]))
                    succ = ev["poses"][
                        np.arange(len(b)),
                        :,
                        idx,
                        0,
                    ].mean(1)
                    key = (
                        f"{mode}-{seed}-"
                        + ("pretrained" if pre else "scratch")
                        + f"-{budget}"
                    )
                    out[key] = {
                        "all_success": succ.mean(),
                        "intermediate_success": succ[intermediate].mean(),
                        "source_range_success": succ[~intermediate].mean(),
                        "log_rigidity_mae": abs(label - np.log(truth)).mean(),
                        "intermediate_rigidity_order": correct,
                    }
    (D / "pretraining.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    {"collect": collect, "fit": fit}[sys.argv[1]]()
