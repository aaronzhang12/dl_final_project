"""Transfer frozen straight-push encoders to a different skill on fresh objects."""

import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from collect import BANK
from learn import (
    decode_prediction,
    features,
    Model,
    encode_actions,
    cost,
    evaluate,
    summary,
)
from sim import D


def load_model(kind, mode, seed):
    model = Model(mode)
    model.load_state_dict(
        torch.load(BANK / f"{kind}-{mode}-{seed}.pt", weights_only=True)
    )
    return model.eval()


def curved(kind):
    s = np.load(BANK / f"{kind}-curve-source.npz")
    e = np.load(BANK / f"{kind}-curve-transfer.npz")
    imgs, _ = features(s)
    imge, _ = features(e)

    def commands(b):
        return torch.cat(
            [encode_actions(b["actions"]), torch.FloatTensor(b["turns"])[:, None]], 1
        )

    act, qa = commands(s), commands(e)
    sp = s["poses"]
    y = torch.FloatTensor(
        np.stack(
            [
                (sp[..., 0] - 0.15) * 6,
                sp[..., 1] * 8,
                np.cos(sp[..., 2]),
                np.sin(sp[..., 2]),
                sp[..., 3],
            ],
            -1,
        ).mean(1)
    )
    out = {}
    for seed in (31, 67):
        for mode in ("static", "pooled", "ordered"):
            enc = load_model(kind, mode, seed)
            with torch.no_grad():
                z, ze = enc.encode(imgs), enc.encode(imge)
            for budget in (8, 24):
                torch.manual_seed(seed)
                head = nn.Sequential(
                    nn.Linear(13, 80),
                    nn.GELU(),
                    nn.Linear(80, 80),
                    nn.GELU(),
                    nn.Linear(80, 5),
                )
                opt = torch.optim.AdamW(head.parameters(), lr=0.002)

                def inp(z, a):
                    return torch.cat(
                        [
                            z[:, None].expand(-1, len(a), -1),
                            a[None].expand(len(z), -1, -1),
                        ],
                        -1,
                    )

                for step in range(400):
                    pr = head(inp(z[: 3 * budget], act))
                    loss = F.smooth_l1_loss(
                        pr[:, :, :4], y[: 3 * budget, :, :4], beta=0.16
                    ) + 0.22 * F.binary_cross_entropy_with_logits(
                        pr[:, :, 4], y[: 3 * budget, :, 4]
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    pr = head(inp(ze, qa)).numpy()
                est = decode_prediction(pr)
                pick = cost(est)[0].argmin(-1)
                out[f"{mode}-{seed}-{budget}"] = summary(
                    evaluate(e["poses"], pick), e["ids"]
                )
    q = e["poses"]
    costs, xy, ang = cost(q)
    out["any_success_available"] = (
        ((xy <= 0.020) & (ang <= np.deg2rad(15)) & (q[:, :, None, :, 3] == 0))
        .any(-1)
        .mean()
        .item()
    )
    out["reference_individual"] = summary(
        np.mean(
            [evaluate(q[:, 1 - r : 2 - r], costs[:, r].argmin(-1)) for r in (0, 1)], 0
        ),
        e["ids"],
    )
    (D / f"{kind}-curved.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind")
    curved(parser.parse_args().kind)
