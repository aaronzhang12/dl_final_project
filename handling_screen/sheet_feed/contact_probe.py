"""Does an independent measurement of guide friction help, given a bend probe?"""

import json
import math
import numpy as np
from PIL import Image, ImageDraw
from sheet import BANK, D


def clip(mu, seed):
    rng = np.random.default_rng(int(seed))
    pos = 0.020 + rng.uniform(-0.001, 0.001)
    # Rigid sled faced with the same stock on a coupon of the guide material.
    # The ramp tilts down over a second. End stop at 120 mm from its pivot.
    vel = 0.0
    frames = []
    times = set(np.rint(np.linspace(0, 720, 17)).astype(int))
    for step in range(721):
        t = step / 600
        ang = np.deg2rad(38) * min(1, t)
        c, s = math.cos(ang), math.sin(ang)
        if step in times:
            im = Image.new("RGB", (96, 80), (236, 233, 224))
            draw = ImageDraw.Draw(im)

            def point(rad, normal=0):
                return (
                    12 + 550 * (rad * c + normal * s),
                    14 + 550 * (rad * s - normal * c),
                )

            draw.line([point(0), point(0.135)], fill=(110, 119, 123), width=3)
            draw.polygon(
                [
                    point(pos + dr, dy)
                    for dr, dy in [
                        (-0.008, 0),
                        (0.008, 0),
                        (0.008, 0.009),
                        (-0.008, 0.009),
                    ]
                ],
                fill=(47, 103, 117),
            )
            x, y = point(pos, 0.005)
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(61, 151, 71))
            frames.append(np.asarray(im.resize((48, 40), Image.Resampling.BOX)))
        accel = 9.81 * (s - 0.80 * mu * c)
        vel = max(0, vel + accel / 600)
        pos = min(0.120, pos + vel / 600)
        if pos >= 0.120:
            vel = 0.0
    return np.array(frames)


def onset(clips):
    r, g, b = np.moveaxis(clips.astype(np.int16), -1, 0)
    mask = (g - r > 25) & (g - b > 18)
    y, x = np.indices(mask.shape[-2:])
    count = mask.sum((-2, -1))
    assert count.min() > 0
    cx = (mask * x).sum((-2, -1)) / count
    cy = (mask * y).sum((-2, -1)) / count
    radius = np.hypot(cx - 6, cy - 7)
    moved = radius - radius[:, :1] > 1.4
    return np.where(moved.any(1), moved.argmax(1), moved.shape[1])


def run():
    import torch
    from torch import nn
    from torch.nn import functional as F
    from evaluate import Model, inputs, targets
    from learn import linear_probe

    s = np.load(BANK / "source.npz")
    e = np.load(BANK / "friction-transfer.npz")

    def observe(bank, groups):
        c = bank["clips"]
        ramp = np.stack([clip(p[5], 901 + g) for p, g in zip(bank["props"], groups)])
        a, sag = inputs({"clips": c})
        b, _ = inputs({"clips": np.stack([c[:, 0], ramp], 1)})
        return a, b, torch.cat([sag, torch.FloatTensor(onset(ramp))[:, None]], 1)

    published = np.load(BANK / "published.npz")
    ap, bp, sp_scalar = observe(published, np.zeros(len(published["props"]), dtype=int))
    a, b, scalar = observe(s, s["ids"] // 4)
    ae, be, se = observe(e, e["groups"])
    mean, sd = scalar.mean(0), scalar.std(0).clamp(min=0.10)
    scalar, se = (scalar - mean) / sd, (se - mean) / sd
    sp_scalar = (sp_scalar - mean) / sd
    sp = np.concatenate(
        [s["poses"], np.load(BANK / "source-geometry.npz")["flat"][:, :, None]], 2
    )
    q = torch.FloatTensor(targets(sp).mean(1))
    p = e["poses"]
    n = len(p)
    ids = np.arange(n)
    source_class = np.column_stack([s["ids"] % 4 >= 2, s["ids"] % 2 == 1])
    # Omit intermediate levels only for low/high diagnostic readout.
    outer = np.isin(ids % 8, [0, 1, 6, 7])
    test_class = np.column_stack([ids % 8 >= 6, ids % 2 == 1])
    mid = ~outer
    res = {}
    vals = {}
    for name in ("sag_flick", "sag_tilt", "two_scalars", "sag_scalar", "tilt_only"):
        for mode in (
            ("vector",) if "scalar" in name else ("pooled", "ordered", "shuffled")
        ):
            for seed in (31, 67):
                torch.manual_seed(seed)
                enc = Model(mode)
                head = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 29))
                opt = torch.optim.AdamW(
                    [*enc.parameters(), *head.parameters()], lr=0.0015
                )

                def code(a, b, sc):
                    if mode == "vector":
                        v = sc[:, :1] if name == "sag_scalar" else sc
                        return F.pad(v, (0, 8 - v.shape[1]))
                    return enc.encode(
                        a
                        if name == "sag_flick"
                        else b[:, [1, 1]]
                        if name == "tilt_only"
                        else b
                    )

                for ep in range(130):
                    for j in torch.randperm(len(a)).split(27):
                        pred = head(code(a[j], b[j], scalar[j]))
                        loss = F.mse_loss(pred, q[j])
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                with torch.no_grad():
                    zs = code(a, b, scalar).numpy()
                    z = code(ae, be, se)
                    key = f"{name}-{mode}-{seed}"
                    readout = linear_probe(
                        zs, z[outer].numpy(), source_class, test_class[outer]
                    )
                    pi = head(code(ap, bp, sp_scalar)).argmax(-1).numpy()
                    published_success = published["poses"][
                        np.arange(len(pi)), :, pi, 0
                    ].mean(1)
                    res[key] = {
                        "readout_rigidity_friction": readout,
                        "published_success": float(published_success.mean()),
                        "published_by_grade": published_success.reshape(-1, 4)
                        .mean(1)
                        .tolist(),
                    }
                    for tag, flip in [
                        ("own", 0),
                        ("swap_friction", 1),
                        ("swap_rigidity", 6),
                    ]:
                        idx = head(z[ids ^ flip]).argmax(-1).numpy()
                        hit = p[ids, :, idx, 0].mean(1)
                        res[key][tag] = [hit.mean(), hit[mid].mean()]
                        if flip == 0:
                            vals[key] = hit
    rng = np.random.default_rng(176)
    sample = rng.integers(0, n // 8, (3000, n // 8))
    res["paired_success"] = {}
    for seed in (31, 67):
        for mode in ("pooled", "ordered", "vector"):
            names = (
                ("two_scalars", "sag_scalar")
                if mode == "vector"
                else ("sag_tilt", "sag_flick")
            )
            left, right = (f"{v}-{mode}-{seed}" for v in names)
            d = (vals[left] - vals[right]).reshape(-1, 8).mean(1)
            res["paired_success"][left + " minus " + right] = [
                d.mean(),
                *np.percentile(d[sample].mean(1), [2.5, 97.5]),
            ]
    # Other-repeat references directly assess whether action ranking benefits.
    quality = targets(p)
    for key, flips in [
        ("known_exterior", list(range(8))),
        ("known_rigidity", [0, 1]),
        ("known_both", [0]),
    ]:
        hit = []
        for r in (0, 1):
            idx = np.mean([quality[ids ^ f, r] for f in flips], 0).argmax(-1)
            hit.append(p[ids, 1 - r, idx, 0].mean())
        res[key] = np.mean(hit)
    res["fixed_source"] = p[:, :, int(q.mean(0).argmax()), 0].mean()
    res["candidate_friction_flip"] = float(np.mean(p[::2, :, :, 0] != p[1::2, :, :, 0]))
    (D / "contact-probe.json").write_text(json.dumps(res, indent=2) + "\n")


def render():
    from review import font

    bank = np.load(BANK / "friction-transfer.npz")
    props = bank["props"][:2]
    pair = [clip(p[5], 901 + bank["groups"][0]) for p in props]
    images = []
    for i in range(17):
        im = Image.new("RGB", (700, 283), "#f2efe7")
        draw = ImageDraw.Draw(im)
        draw.text(
            (17, 12),
            "A second probe measures guide friction",
            font=font(23, True),
            fill="#243d45",
        )
        for j, frames in enumerate(pair):
            left = 18 + j * 340
            im.paste(
                Image.fromarray(frames[i]).resize((264, 174), Image.Resampling.NEAREST),
                (left + 18, 78),
            )
            draw.text(
                (left, 53),
                ["Low-friction stock", "High-friction stock"][j],
                font=font(16, True),
                fill="#243d45",
            )
        draw.text(
            (17, 257),
            "Both sleds face the same guide material and follow the same ramp tilt.",
            font=font(14),
            fill="#243d45",
        )
        images.append(im)
    images[0].save(
        D / "tilt.gif",
        save_all=True,
        append_images=images[1:],
        duration=[120] * 16 + [1200],
        loop=0,
    )


if __name__ == "__main__":
    import sys

    render() if sys.argv[1:] == ["render"] else run()
