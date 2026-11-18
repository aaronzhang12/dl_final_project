"""Structural shift: multiple independently retained inserts coupled through one shell."""

from package_inspection import np, torch, nn, json, D, film, population
from transfer import moments, ridge


def responses(n, count, seed, rate):
    r = np.random.default_rng(seed)
    outer = population(n, seed + 7)
    load = np.stack([population(n, seed + 21 + 95 * j) for j in range(count)])
    M = outer[1]
    masses = load[:, 2]
    stiffness = load[:, 3]
    damping = load[:, 4]
    gap = outer[0] * np.clip(load[:, 5] / load[:, 0], 0.1, 0.55)
    traces = []
    ys = []
    for mode, force_level in [
        ("tap", 1.15),
        ("sweep", 0.82),
        ("query", 2.25),
        ("query", 3.3),
        ("query", 4.5),
        ("query", 5.7),
    ]:
        x = r.uniform(-0.0004, 0.0004, n)
        u = np.tile(x, (count, 1))
        v = np.zeros(n)
        z = np.zeros_like(u)
        peak = np.zeros(n)
        path = []
        amp = r.uniform(0.98, 1.02, n)
        times = set(np.linspace(0, round(1.2 * rate) - 1, 36).astype(int))
        for i in range(round(1.2 * rate)):
            t = i / rate
            if mode == "tap":
                force = force_level * np.sin(np.pi * t / 0.1) if t < 0.1 else 0.0
            elif mode == "sweep":
                force = (
                    force_level
                    * np.sin(2 * np.pi * (2 * t + 3 * t * t))
                    * np.sin(np.pi * t / 0.75) ** 2
                    if t < 0.75
                    else 0.0
                )
            else:
                force = force_level * np.sin(np.pi * t / 0.12) if t < 0.12 else 0.0
            rel = u - x
            rv = z - v
            contact = np.sign(rel) * np.where(
                abs(rel) > gap,
                np.maximum(
                    0, load[:, 6] * (abs(rel) - gap) + load[:, 7] * rv * np.sign(rel)
                ),
                0,
            )
            internal = stiffness * rel + damping * rv + contact
            v += (
                (amp * force - outer[8] * x - outer[9] * v + internal.sum(0)) / M / rate
            )
            z -= internal / masses / rate
            x += v / rate
            u += z / rate
            peak = np.maximum(peak, abs(contact).max(0))
            if i in times:
                path.append(x.copy())
        if mode == "query":
            ys.append(peak)
        else:
            _, f = film(np.array(path).T, outer[0], r)
            traces.append(f[:, :, 0] - f[:, :1, 0])
    return np.stack(traces, -1), np.stack(ys, -1)


def main():
    # The original encoders stay fixed. Fit only new linear output heads on
    # independent multi-compartment examples; also test a single-compartment head.
    encoders = []
    for seed in (11, 54):
        ckpt = torch.load(D / f"shock-encoder-{seed}.pt", weights_only=True)
        net = nn.Sequential(
            nn.Linear(72, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 48),
            nn.GELU(),
            nn.Linear(48, 8),
        )
        net.load_state_dict(ckpt["encoder"])
        encoders.append((net, ckpt))
    banks = []
    for count, n, rate, start in [
        (1, 160, 2000, 4110),
        (2, 160, 2000, 14411),
        (2, 320, 4000, 30143),
        (3, 320, 4000, 52299),
    ]:
        chunks = [responses(80, count, start + j, rate) for j in range(n // 80)]
        z, y = [np.concatenate(a) for a in zip(*chunks)]
        x = z.reshape(len(z), -1)
        f = {"trajectory": x, "spectral": moments(z), "shared": np.zeros((n, 1))}
        for i, (net, c) in enumerate(encoders):
            with torch.no_grad():
                f[f"frozen{(11, 54)[i]}"] = net(
                    (torch.FloatTensor(x) - c["mean"]) / c["scale"]
                ).numpy()
        banks.append((f, y))
    report = {}
    for h in range(2):
        a, ya = banks[h]
        for j in range(2):
            b, yb = banks[2 + j]
            report[f"head_on_{h + 1}_test_{j + 2}"] = {
                name: abs(ridge(f, ya, b[name]) - yb).mean() for name, f in a.items()
            }
    (D / "compartments.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
