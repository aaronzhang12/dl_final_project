"""Use a probe from the same silhouette with different hidden ballast or friction."""

from confirm import D, np, pixels, neural, json
import torch


def main():
    train = np.load(D / "runs.npz")
    fresh = np.load(D / "confirmation.npz")
    a = pixels(train["clips"])
    b = pixels(fresh["clips"])
    ix = np.arange(len(fresh["objects"]))
    v = b.reshape(len(ix), 2, *b.shape[1:])
    test = torch.cat([v[ix ^ i].flatten(0, 1) for i in (0, 1, 2, 3)])
    report = {}
    for task in ("tray", "push"):

        def costs(d):
            return (
                d["pushes"][..., 0] * 1000
                if task == "push"
                else d["trays"][..., 1] + 2 * (d["trays"][..., 0] > 0.020)
            )

        y = costs(fresh)
        report[task] = {}
        for mode in ("static", "pooled", "ordered"):
            for seed in (31, 67):
                all_picks = neural(
                    a, test, costs(train).mean(1), y.shape[-1], mode, seed
                ).reshape(4, len(ix), 2)
                costs_by_swap = np.array(
                    [y[ix[:, None], np.arange(2), p] for p in all_picks]
                )
                result = {}
                for i, name in enumerate(
                    ("correct", "opposite_ballast", "other_friction", "both_wrong")
                ):
                    delta = (
                        (costs_by_swap[i] - costs_by_swap[0])
                        .reshape(-1, 4, 2)
                        .mean((1, 2))
                    )
                    result[name] = {
                        "cost": costs_by_swap[i].mean(),
                        "penalty_ci": np.percentile(
                            np.random.default_rng(905)
                            .choice(delta, (4000, len(delta)))
                            .mean(1),
                            [2.5, 97.5],
                        ).tolist(),
                    }
                report[task][mode + str(seed)] = result
    (D / "wrong-probe.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
