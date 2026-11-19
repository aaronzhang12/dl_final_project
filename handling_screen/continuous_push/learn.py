"""Continuous expected-error scoring. All five neural priors see numeric goals and commands."""

import json
import time
import io
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import torch
from torch import nn
from physics import DATA, OUT, REF, SPLITS, loadcfg, metrics, objects
from surface import Surface, gnorm, anorm
from data import extra

torch.set_num_threads(2)
NAMES = (
    "shared-net",
    "image",
    "nudge-video",
    "full-video",
    "nudge-motion",
    "full-motion",
)


def rgbfeat(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return (
        (rgb.reshape(*rgb.shape[:-3], 16, 6, 16, 6, 3).mean((-4, -2)) / 255.0) - 0.55
    ).reshape(*rgb.shape[:-3], 768)


def measured(clip):
    # Blue silhouette centroid and a rotation estimate from its strongest angular harmonic.
    points = []
    moments = []
    for rgb in clip:
        r, g, b = rgb.astype(float).transpose(2, 0, 1)
        y, x = np.where((b - r > 50) & (b - g > 10))
        if len(x) == 0:
            continue
        z = x - 1j * y
        points.append(np.array([x.mean(), -y.mean()]))
        d = (z - z.mean()) / max(np.sqrt(np.mean(abs(z - z.mean()) ** 2)), 1)
        moments.append(
            [np.mean(d**j) / max(np.mean(abs(d) ** j), 1e-8) for j in (2, 3, 4)]
        )
    if len(points) < 2:
        return np.zeros(3)
    m = np.asarray(moments)
    j = abs(m[0]).argmax()
    angle = (
        0
        if abs(m[0, j]) < 0.07
        else np.rad2deg(
            (np.unwrap(np.angle(m[:, j]))[-1] - np.angle(m[0, j])) / (j + 2)
        )
    )
    # 0.35 m nominal camera width at table height, corrected to a fixed 60 mm top plane.
    return np.r_[
        (points[-1] - points[0]) * (350 * (0.58 - 0.060) / 0.58 / 96), angle
    ] / [100, 60, 90]


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


class Net(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.image = nn.Sequential(
            nn.Linear(768, 40), nn.LayerNorm(40), nn.GELU(), nn.Linear(40, 12)
        )
        if method.endswith("video"):
            self.frame = nn.Sequential(nn.Linear(768, 48), nn.LayerNorm(48), nn.GELU())
            self.gru = nn.GRU(48, 48, batch_first=True)
            self.code = nn.Linear(48, 8)
        zdim = 8 if method.endswith("video") else 3 if method.endswith("motion") else 0
        self.head = nn.Sequential(
            nn.Linear(12 + zdim + 7 + 1, 96),
            nn.GELU(),
            nn.Linear(96, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def context(self, view, clip, motion):
        v = (
            self.image(view)
            if self.method != "shared-net"
            else view.new_zeros(len(view), 12)
        )
        if self.method.endswith("video"):
            v = torch.cat([v, self.code(self.gru(self.frame(clip))[1][0])], -1)
        if self.method.endswith("motion"):
            v = torch.cat([v, motion], -1)
        return v

    def forward(self, v, features, base):
        v = v[:, None].expand(-1, features.shape[1], -1)
        return base + 50 * self.head(
            torch.cat([v, features, base[:, :, None] / 50], -1)
        ).squeeze(-1)


def encode_raw(raw):
    clip = raw["clips"]
    return rgbfeat(clip), np.array([[measured(c) for c in pair] for pair in clip])


def dataset(split, surface):
    train = split == "train"
    cfg = loadcfg()
    goals = np.array(
        cfg["source_goals"] if train else cfg["test_goals"] + cfg["reference_goals"]
    )
    # Allocate per build before pooling, retaining action and reset indices.
    rows = []
    for g in SPLITS[split]:
        with np.load(DATA / f"{split}-{g}.npz") as f:
            views = rgbfeat(f["views"])
            clips = f["clips"]
            poses = f["endpoints"]
            for b, obj in enumerate(objects(g)):
                c, m = encode_raw({"clips": clips[b]})
                acts = np.vstack([REF, extra(g, b)]) if train else REF
                base = surface.grid(goals, acts)[..., 0]
                y = metrics(obj, poses[b, None, :, :3], goals[:, None])[..., 0]
                rows.append((views[b], c, m, anorm(acts), base, y))
    return [tensor(np.stack(s)) for s in zip(*rows)], tensor(gnorm(goals))


def fit():
    start = time.perf_counter()
    surface = Surface()
    train, goals = dataset("train", surface)
    val, vg = dataset("val", surface)
    input_s = time.perf_counter() - start
    report = {}
    states = {}
    for name in NAMES:
        tick = time.perf_counter()
        torch.manual_seed(317)
        rng = np.random.default_rng(417)
        net = Net(name)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0013)
        best = np.inf
        trace = {}
        slot = int(name.startswith("full"))
        view, clips, motion, acts, base, labels = train
        for step in range(1, 1801):
            b = torch.from_numpy(rng.integers(len(view), size=24))
            r = torch.from_numpy(rng.integers(2, size=24))
            j = torch.from_numpy(rng.integers(2, size=24))
            a = torch.from_numpy(rng.integers(64, size=(24, 48))) * 2 + r[:, None]
            t = torch.from_numpy(rng.integers(len(goals), size=(24, 48)))
            z = net.context(view[b, r], clips[b, j, slot], motion[b, j, slot])
            ix = b[:, None]
            pred = net(z, torch.cat([goals[t], acts[ix, a]], -1), base[ix, t, a])
            loss = ((pred - labels[ix, t, a]) / 50).square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            if step in (500, 1100, 1800):
                v, c, m, ac, bs, y = val
                with torch.no_grad():
                    z = net.context(v[:, 0], c[:, 0, slot], m[:, 0, slot])
                    pred = grid(net, z, vg, ac[0], bs[0])
                    pick = pred.argmin(2)
                    error = y.gather(2, pick[..., None]).mean().item()
                trace[step] = error
                if error < best:
                    best = error
                    states[name] = {
                        k: v.detach().clone() for k, v in net.state_dict().items()
                    }
                    epoch = step
        report[name] = dict(
            checkpoint=epoch,
            validation_mm=trace,
            training_wall_s=time.perf_counter() - tick,
        )
        print(name, report[name], flush=True)
    report["data_preparation_s"] = input_s
    (OUT / "training.json").write_text(json.dumps(report, indent=2))
    with ZipFile(OUT / "models.zip", "w", ZIP_DEFLATED) as z:
        for name, state in states.items():
            f = io.BytesIO()
            torch.save(state, f)
            z.writestr(name + ".pt", f.getvalue())


@torch.inference_mode()
def grid(net, context, goals, acts, base):
    nt, na = len(goals), len(acts)
    x = torch.cat(
        [goals[:, None].expand(-1, na, -1), acts[None].expand(nt, -1, -1)], -1
    ).reshape(1, -1, 7)
    outputs = []
    for v in context.split(4):
        outputs.append(
            net(
                v, x.expand(len(v), -1, -1), base.reshape(1, -1).expand(len(v), -1)
            ).reshape(len(v), nt, na)
        )
    return torch.cat(outputs)


def models():
    out = {}
    with ZipFile(OUT / "models.zip") as z:
        for name in NAMES:
            net = Net(name)
            net.load_state_dict(
                torch.load(io.BytesIO(z.read(name + ".pt")), weights_only=True)
            )
            out[name] = net.eval().requires_grad_(False)
    return out


if __name__ == "__main__":
    fit()
