"""Equal-count positive/negative fingertip probes, with fixed or varying commands."""

from mixed import D, p, np, run, setting


def main():
    p.connect(p.DIRECT)
    for fresh, ids in [(False, range(400)), (True, range(1000, 1160))]:
        clips = {"fixed": [], "varied": []}
        cmd = []
        for j in ids:
            o = setting(j)
            rng = np.random.default_rng(7773 + j)
            rate = 360 if fresh else 240
            fixed = [(s * 0.012, 0.045, 0.30) for s in (-1, 1)]
            varied = [
                (
                    s * rng.uniform(0.003, 0.023),
                    rng.uniform(0.030, 0.065),
                    rng.uniform(0.19, 0.39),
                )
                for s in (-1, 1)
            ]
            cmd.append(varied)
            for k, actions in [("fixed", fixed), ("varied", varied)]:
                clips[k].append(
                    [
                        run(o, 21121 + 9 * j + i, "explore", a, rate)
                        for i, a in enumerate(actions)
                    ]
                )
        np.savez_compressed(
            D / ("probes-fresh.npz" if fresh else "probes-source.npz"),
            commands=cmd,
            **clips,
        )


if __name__ == "__main__":
    main()
