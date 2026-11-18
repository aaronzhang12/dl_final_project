"""Independent multi-load prediction benchmark; estimate acceptable shock levels."""

from package_inspection import population, simulate, film, D, torch, nn, np, json

LEVELS = (2.25, 3.3, 4.5, 5.7)


def batch(n, seed, rate):
    params = population(n, seed)
    feats = []
    for i, mode in enumerate(("tap", "sweep")):
        x, _ = simulate(params, mode, seed + 10 + i, rate)
        _, feat = film(x, params[0], np.random.default_rng(seed + i + 2))
        feats.append(feat)
    x = np.concatenate(feats, -1)
    y = np.stack(
        [simulate(params, "handling", seed + 18, rate, v)[1] for v in LEVELS], -1
    )
    return x, y


def data(count, seed, rate):
    parts = [batch(80, seed + 101 * j, rate) for j in range(count // 80)]
    return [np.concatenate(a) for a in zip(*parts)]


def nearest(x, y, n, k):
    ys = []
    for b in np.array_split(x[n:], 12):
        dist = ((b[:, None] - x[None, :n]) ** 2).mean(-1)
        idx = np.argpartition(dist, k, axis=1)[:, :k]
        weight = 1 / np.maximum(0.00001, np.take_along_axis(dist, idx, axis=1))
        ys.append((y[idx] * weight[:, :, None]).sum(1) / weight.sum(1, keepdims=True))
    return np.concatenate(ys)


def fit(x, y, n, nv, seed):
    torch.manual_seed(seed)
    tx = torch.FloatTensor(x)
    ty = torch.FloatTensor(np.log1p(y))
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Linear(128, 96),
        nn.GELU(),
        nn.Linear(96, 4),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    best = float("inf")
    for ep in range(160):
        for ids in torch.randperm(n).split(128):
            opt.zero_grad()
            err = (net(tx[ids]) - ty[ids]).abs().mean()
            err.backward()
            opt.step()
        if ep % 5 == 0:
            with torch.no_grad():
                val = (
                    (torch.expm1(net(tx[n : n + nv])) - torch.expm1(ty[n : n + nv]))
                    .abs()
                    .mean()
                    .item()
                )
                if val < best:
                    best = val
                    pred = torch.expm1(net(tx[n + nv :])).numpy()
    return pred


def accepted_levels(y):
    # Highest tested level with all lower levels within the assumed 8 N engineering limit.
    return np.cumprod(y <= 8, axis=1).sum(1)


def main():
    n, nv, nt = 2400, 320, 480
    parts = [data(n, 31700, 2000), data(nv, 61700, 2000), data(nt, 91700, 4000)]
    x, y = [np.concatenate(a) for a in zip(*parts)]
    z = x[:, :, [0, 2]] - x[:, :1, [0, 2]]
    v = np.diff(z, axis=1)
    specs = np.concatenate(
        [
            abs(np.fft.rfft(z, axis=1))[:, 1:9].reshape(len(z), -1),
            z.max(1),
            z.min(1),
            v.max(1),
            v.min(1),
        ],
        -1,
    )
    feat = {
        "static": x[:, 0],
        "extrema": np.concatenate([z.max(1), z.min(1), v.max(1), v.min(1)], 1),
        "spectrum": specs,
        "tap": z[:, :, 0],
        "sweep": z[:, :, 1],
        "both": z.reshape(len(z), -1),
        "pooled": x.mean(1),
        "shuffled": np.take_along_axis(
            z,
            np.random.default_rng(129).random(z.shape[:2]).argsort(1)[:, :, None],
            axis=1,
        ).reshape(len(z), -1),
    }
    target = y[n + nv :]
    truth = accepted_levels(target)
    preds = {"shared": np.tile(np.median(y[:n], axis=0), (nt, 1))}
    for name, f in feat.items():
        f = ((f - f[:n].mean(0)) / np.maximum(0.1, f[:n].std(0))).astype("float32")
        if name in ("both", "spectrum"):
            knns = [nearest(f, y, n, k) for k in (3, 7, 15, 31)]
            best = min(knns, key=lambda a: abs(a[:nv] - y[n : n + nv]).mean())
            preds[name + "_neighbor"] = best[nv:]
        for seed in (11, 54):
            preds[name + str(seed)] = fit(f, y, n, nv, seed)
        print(name, flush=True)
    report = {
        "sizes": [n, nv, nt],
        "levels": LEVELS,
        "capacity_histogram": np.bincount(truth, minlength=5).tolist(),
        "scores": {},
    }
    for name, pred in preds.items():
        certified_pred = accepted_levels(pred)
        loss = abs(pred - target).mean(1)
        gain = abs(preds["spectrum_neighbor"] - target).mean(1) - loss
        report["scores"][name] = {
            "mae_N": loss.mean(),
            "correct": np.mean(certified_pred == truth),
            "overrated": np.mean(certified_pred > truth),
            "gain_ci_vs_spectral_neighbor": np.percentile(
                np.random.default_rng(3).choice(gain, (4000, nt)).mean(1), [2.5, 97.5]
            ).tolist(),
        }
    (D / "shock-envelope.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
