"""Can an eight-dimensional probe representation transfer to a different handling waveform?"""

from shock_envelope import batch, LEVELS
from package_inspection import population, simulate, torch, nn, np, D, json


def bank(n, seed, rate, brake):
    inputs = []
    ys = []
    for j in range(n // 80):
        s = seed + 101 * j
        x, y = batch(80, s, rate)
        inputs.append(x)
        if brake:
            par = population(80, s)
            y = np.stack(
                [simulate(par, "braking", s + 23, rate, level)[1] for level in LEVELS],
                -1,
            )
        ys.append(y)
    return np.concatenate(inputs), np.concatenate(ys)


def moments(z):
    v = np.diff(z, axis=1)
    return np.concatenate(
        [
            z.min(1),
            z.max(1),
            v.min(1),
            v.max(1),
            abs(np.fft.rfft(z, axis=1))[:, 1:9].reshape(len(z), -1),
        ],
        1,
    )


def ridge(x, y, query):
    mu = x.mean(0)
    sd = np.maximum(0.05, x.std(0))
    a = (x - mu) / sd
    b = (query - mu) / sd
    coef = np.linalg.solve(a.T @ a + 2 * np.eye(a.shape[1]), a.T @ (y - y.mean(0)))
    return b @ coef + y.mean(0)


def main():
    ns, na, nt = 2400, 160, 480
    src, ys = bank(ns, 211000, 2000, False)
    adapt, ya = bank(na, 311000, 2000, True)
    test, yt = bank(nt, 411000, 4000, True)
    x = np.concatenate([src, adapt, test])
    motion = x[:, :, [0, 2]] - x[:, :1, [0, 2]]
    z = motion.reshape(len(x), -1)
    ty = torch.FloatTensor(np.log1p(ys))
    results = {}
    features = {"static": x[:, 0], "spectrum": moments(motion), "ordered_trajectory": z}
    for name, z in [("frozen", z), ("spectral_frozen", features["spectrum"])]:
        mu = z[:ns].mean(0)
        sd = np.maximum(0.1, z[:ns].std(0))
        tx = torch.FloatTensor((z - mu) / sd)
        for seed in (11, 54):
            torch.manual_seed(seed)
            encoder = nn.Sequential(
                nn.Linear(tx.shape[1], 96),
                nn.LayerNorm(96),
                nn.GELU(),
                nn.Linear(96, 48),
                nn.GELU(),
                nn.Linear(48, 8),
            )
            head = nn.Linear(8, 4)
            with torch.no_grad():
                if name == "frozen":
                    features["random" + str(seed)] = encoder(tx).numpy()
            opt = torch.optim.AdamW(
                [*encoder.parameters(), *head.parameters()], lr=0.001
            )
            for _ in range(100):
                for ids in torch.randperm(ns).split(128):
                    opt.zero_grad()
                    loss = (head(encoder(tx[ids])) - ty[ids]).abs().mean()
                    loss.backward()
                    opt.step()
            path = D / (
                f"shock-encoder-{seed}.pt"
                if name == "frozen"
                else f"spectral-encoder-{seed}.pt"
            )
            torch.save(
                {
                    "encoder": encoder.state_dict(),
                    "mean": torch.FloatTensor(mu),
                    "scale": torch.FloatTensor(sd),
                },
                path,
            )
            with torch.no_grad():
                original = encoder(tx)
            saved = torch.load(path, weights_only=True)
            encoder.load_state_dict(saved["encoder"])
            with torch.no_grad():
                emb = encoder((torch.FloatTensor(z) - saved["mean"]) / saved["scale"])
            assert torch.allclose(original, emb, atol=0.00002)
            features[name + str(seed)] = emb.numpy()
    for k in (16, 64, 160):
        out = {}
        for name, f in features.items():
            pred = ridge(f[ns : ns + k], ya[:k], f[ns + na :])
            err = abs(pred - yt).mean(1)
            out[name] = {
                "mae_N": err.mean(),
                "median_absolute_N": np.median(abs(pred - yt)),
            }
            subsets = [
                np.random.default_rng(209 + i).permutation(na)[:k] for i in range(20)
            ]
            draw_errors = [
                np.mean(abs(ridge(f[ns + ix], ya[ix], f[ns + na :]) - yt))
                for ix in subsets
            ]
            out[name]["support_resample_mean_N"] = np.mean(draw_errors)
            out[name]["support_resample_range_N"] = [
                np.min(draw_errors),
                np.max(draw_errors),
            ]
        results[k] = out
    (D / "transfer.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
