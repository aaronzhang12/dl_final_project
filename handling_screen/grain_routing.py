"""Spend closed-gate rocking tests on a subset of a fresh queue of grain batches."""

from granular_learn import D, np, shrink, neural, json


def main():
    banks = [
        np.load(D / f)
        for f in ("granular.npz", "granular-fresh.npz", "granular-routing.npz")
    ]
    n, nc, nt = [len(b["materials"]) for b in banks]
    # Both policies observe exactly the same initial image from the rocking fixture.
    x = shrink(np.concatenate([b["films"] for b in banks]))[:, [1, 1]]
    y = np.concatenate([b["labels"].mean(1) for b in banks])
    summary = {}
    for seed in (31, 67):
        static = neural(x, y, n, "static", seed)
        rocked = neural(x, y, n, "ordered", seed)
        gain = (abs(static - y[n:]) - abs(rocked - y[n:])).mean(1)
        # The purchase decision uses only a static prediction of the three aperture outcomes.
        f = np.c_[static, static**2]
        xm = f[:nc].mean(0)
        xs = np.maximum(0.05, f[:nc].std(0))
        f = (f - xm) / xs
        coef = np.linalg.solve(
            f[:nc].T @ f[:nc] + 12 * np.eye(f.shape[1]),
            f[:nc].T @ (gain[:nc] - gain[:nc].mean()),
        )
        predicted = f[nc:] @ coef
        delta = gain[nc:]
        static_loss = abs(static[nc:] - y[n + nc :]).mean(1)
        results = {}
        for frac in (0, 0.25, 0.5, 0.75, 1):
            k = round(frac * nt)
            chosen = np.zeros(nt, bool)
            chosen[np.argsort(-predicted)[:k]] = True
            oracle = np.zeros(nt, bool)
            oracle[np.argsort(-delta)[:k]] = True
            group_diff = (delta * (chosen.astype(float) - frac)).reshape(-1, 4).mean(1)
            results[str(frac)] = {
                "learned": (static_loss - delta * chosen).mean(),
                "random_expected": (static_loss - frac * delta).mean(),
                "hindsight": (static_loss - delta * oracle).mean(),
                "gain_over_random_ci": np.percentile(
                    np.random.default_rng(147)
                    .choice(group_diff, (4000, len(group_diff)))
                    .mean(1),
                    [2.5, 97.5],
                ).tolist(),
            }
        summary[seed] = results
    (D / "grain-routing.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
