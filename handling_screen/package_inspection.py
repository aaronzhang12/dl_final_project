"""Reduced-order simulation of compliant package inspection. SI units."""

from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from PIL import Image

D = Path(__file__).resolve().parent
torch.set_num_threads(2)


def population(n, seed):
    r = np.random.default_rng(seed)
    # outer half-width, shell/insert masses, insert stiffness and damping,
    # free travel, stop stiffness and damping, fixture stiffness and damping
    width = r.uniform(0.036, 0.070, n)
    return np.stack(
        [
            width,
            2.8 * width * r.uniform(0.75, 1.25, n),
            r.uniform(0.04, 0.28, n),
            np.exp(r.uniform(np.log(0.4), np.log(140), n)),
            r.uniform(0.04, 0.95, n),
            width * r.uniform(0.13, 0.54, n),
            r.uniform(1100, 2500, n),
            r.uniform(2, 6, n),
            r.uniform(48, 53, n),
            r.uniform(0.30, 0.42, n),
        ]
    )


def simulate(params, mode, seed, rate, shock=4.5, record=False):
    w, M, m, k, c, gap, K, C, ks, cs = params
    r = np.random.default_rng(seed)
    n = len(w)
    amp = r.uniform(0.98, 1.02, n)
    x = r.uniform(-0.0004, 0.0004, n)
    u = x.copy()
    v = np.zeros(n)
    z = v.copy()
    peak = v.copy()
    path = []
    history = []
    total = 1.2
    samples = set(np.linspace(0, int(total * rate) - 1, 36).astype(int))
    for i in range(int(total * rate)):
        t = i / rate
        if mode == "tap":
            force = amp * (1.15 * np.sin(np.pi * t / 0.10) if t < 0.10 else 0)
        elif mode == "sweep":
            force = amp * (
                0.82
                * np.sin(2 * np.pi * (2 * t + 3 * t * t))
                * np.sin(np.pi * t / 0.75) ** 2
                if t < 0.75
                else 0
            )
        elif mode == "braking":
            # Separate operation: slower acceleration followed by a brief, opposite braking pulse.
            force = amp * (
                0.65 * shock * np.sin(np.pi * t / 0.18)
                if t < 0.18
                else -shock * np.sin(np.pi * (t - 0.22) / 0.09)
                if 0.22 <= t < 0.31
                else 0.0
            )
        else:
            force = amp * (shock * np.sin(np.pi * t / 0.12) if t < 0.12 else 0)
        rel = u - x
        rv = z - v
        # Unilateral, repulsive stop contact on either wall.
        contact = np.sign(rel) * np.where(
            abs(rel) > gap,
            np.maximum(0, K * (abs(rel) - gap) + C * rv * np.sign(rel)),
            0,
        )
        load = k * rel + c * rv + contact
        v += (force - ks * x - cs * v + load) / M / rate
        z -= load / m / rate
        x += v / rate
        u += z / rate
        peak = np.maximum(peak, abs(contact))
        if record:
            history.append(np.stack([x.copy(), u.copy(), abs(contact)]))
        if i in samples:
            path.append(x.copy())
    if record:
        return np.array(history)
    return np.array(path).T, peak


def film(path, width, rng):
    n, t = path.shape
    # Subpixel antialiased RGB projection of a marked opaque housing onto a line camera.
    px = np.arange(128)[None, None, :]
    center = 63.5 + path[:, :, None] * 480 + rng.uniform(-2, 2, (n, 1, 1))
    coverage = np.clip(width[:, None, None] * 480 + 0.5 - abs(px - center), 0, 1)
    shade = rng.uniform(0, 12, (n, 1, 1))
    image = 208 + coverage[..., None] * (
        np.array([35, 77, 162]) + shade[..., None] - 208
    )
    image += rng.normal(0, 1.5, image.shape)
    rgb = np.clip(image, 0, 255).astype("uint8")
    weight = np.where(
        rgb[..., 2].astype(float) - rgb[..., 0] > 18,
        (208 - rgb[..., 0].astype(float)).clip(0),
        0,
    )
    location = (weight * px).sum(-1) / weight.sum(-1)
    return rgb, np.stack([location, weight.sum(-1) / weight.max(-1)], -1)


class Encoder(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.gru = nn.GRU(nf, 28, batch_first=True)
        self.head = nn.Linear(28, 1)

    def forward(self, x):
        return self.head(self.gru(x)[1][0]).flatten()


def train(x, y, n, ordered, seed):
    torch.manual_seed(seed)
    mu = x[:n].mean(axis=tuple(range(x.ndim - 1)))
    sd = np.maximum(0.1, x[:n].std(axis=tuple(range(x.ndim - 1))))
    a = torch.FloatTensor((x - mu) / sd)
    net = (
        Encoder(a.shape[-1])
        if ordered
        else nn.Sequential(
            nn.Flatten(),
            nn.Linear(a[0].numel(), 48),
            nn.GELU(),
            nn.Linear(48, 1),
            nn.Flatten(0),
        )
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    label = torch.FloatTensor(np.log1p(y[:n]))
    for _ in range(70):
        for j in torch.randperm(n).split(96):
            opt.zero_grad()
            loss = (net(a[j]) - label[j]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
    with torch.no_grad():
        return np.expm1(net(a[n:]).numpy())


def main():
    n = 640
    params = np.concatenate([population(n, 894), population(240, 1792)], 1)
    rng = np.random.default_rng(223)
    tracks = []
    raw = []
    for mode in ("tap", "sweep"):
        paths, _ = simulate(params, mode, 37 if mode == "tap" else 81, 2000)
        filmstrip, features = film(paths, params[0], rng)
        tracks.append(features)
        # Pixel baseline on downsampled RGB, still preserving the shell's translation.
        raw.append(
            filmstrip.reshape(len(paths), 36, 32, 4, 3)
            .mean(3)
            .reshape(len(paths), 36, -1)
        )
        if mode == "tap":
            gallery = Image.new("RGB", (6 * 128, 4 * 46), "white")
            for j in range(4):
                for a, i in enumerate((0, 3, 6, 10, 15, 24)):
                    pic = np.repeat(filmstrip[n + j, i][None, :, :], 25, 0)
                    gallery.paste(Image.fromarray(pic), (a * 128, j * 46 + 14))
            gallery.save(D / "inspection-projection.png")
    _, y = simulate(params, "handling", 188, 2000)
    _, fine = simulate(params[:, n:], "handling", 188, 4000)
    # Identical perturbations for integration sensitivity.
    _, coarse = simulate(params[:, n:], "handling", 188, 2000)
    f = np.concatenate(tracks, -1)
    r = np.concatenate(raw, -1)
    preds = {"mean": np.full(240, np.median(y[:n]))}
    motion = f[:, :, [0, 2]] - f[:, :1, [0, 2]]
    velocity = np.diff(motion, axis=1)
    spectrum = abs(np.fft.rfft(motion, axis=1))
    descriptors = np.concatenate(
        [
            motion.min(1),
            motion.max(1),
            velocity.min(1),
            velocity.max(1),
            np.sqrt((motion**2).mean(1)),
            np.sqrt((motion[:, -12:] ** 2).mean(1)),
            spectrum[:, 1:9].reshape(len(f), -1),
        ],
        1,
    )
    flat = motion.reshape(len(f), -1)
    for label, data in [("motion_neighbor", flat), ("spectral_neighbor", descriptors)]:
        scale = np.maximum(0.1, data[:n].std(0))
        distance = (((data[n:, None] - data[None, :n]) / scale) ** 2).mean(-1)
        preds[label] = np.median(y[np.argsort(distance, axis=1)[:, :7]], axis=1)
    for seed in (11, 54):
        for name, x, order in [
            ("spectral", descriptors, False),
            ("static", f[:, 0], False),
            ("pooled", f.mean(1), False),
            (
                "extrema",
                np.concatenate([f.min(1), f.max(1), f.mean(1), f.std(1)], 1),
                False,
            ),
            ("tap", tracks[0], True),
            ("sweep", tracks[1], True),
            ("both", f, True),
            (
                "shuffled",
                np.stack(
                    [
                        seq[p]
                        for seq, p in zip(
                            f,
                            np.random.default_rng(777).random((len(f), 36)).argsort(1),
                        )
                    ]
                ),
                True,
            ),
            ("raw_static", r[:, 0], False),
            ("raw_pooled", r.mean(1), False),
            ("raw_ordered", r, True),
        ]:
            preds[name + str(seed)] = train(x, y, n, order, seed)
        print("seed", seed, flush=True)
    target = y[n:]
    report = {
        "train": n,
        "held_out": len(target),
        "peak_N_quantiles": np.percentile(target, [0, 25, 50, 75, 100]).tolist(),
        "above_2N": float((target > 2).mean()),
        "timestep_peak_mae_N": abs(fine - coarse).mean(),
        "scores": {},
    }
    for name, pred in preds.items():
        error = abs(pred - target)
        diff = abs(preds["extrema11"] - target) - error
        report["scores"][name] = {
            "mae_N": error.mean(),
            "gain_ci_vs_extrema": np.percentile(
                np.random.default_rng(4).choice(diff, (4000, len(diff))).mean(1),
                [2.5, 97.5],
            ).tolist(),
            "balanced_accuracy_2N": 0.5
            * ((pred[target > 2] > 2).mean() + (pred[target <= 2] <= 2).mean()),
        }
    (D / "inspection.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
