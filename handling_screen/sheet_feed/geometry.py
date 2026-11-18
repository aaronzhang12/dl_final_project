"""A level feed and a level feed lifted by the observed sag, no fitted parameters."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from sheet import BANK, D, execute


def run_one(arg):
    prop, group, cmd, thickness, rate, base = arg
    return [
        execute(prop, cmd, base + group * 3 + r, rate=rate, thickness=thickness)[0]
        for r in (0, 1)
    ]


def main():
    from published import stock_rows

    out = {}
    for part in ("source", "library", "published"):
        b = np.load(BANK / f"{part}.npz")
        rgb = b["clips"][:, 0].astype(np.int16)
        mask = (rgb[..., 1] - rgb[..., 2] > 12) & (rgb[..., 1] - rgb[..., 0] > 22)
        area = mask.sum((-2, -1))
        first = (area > 0).argmax(1)
        last = area.shape[1] - 1 - (area[:, ::-1] > 0).argmax(1)
        iy = np.indices(mask.shape[-2:])[0]

        def height(j):
            m = mask[np.arange(len(mask)), j]
            return (m * iy).sum((1, 2)) / np.maximum(1, m.sum((1, 2)))

        sag = np.clip((height(last) - height(first)) / (565 / 2), -0.012, 0.053)
        props = b["props"]
        n = len(props)
        if part == "published":
            groups = np.zeros(n, int)
            thickness = np.repeat([t * 1e-6 for _, _, _, t, _, _ in stock_rows()], 4)
            rate, base = 3600, 90001
        else:
            groups = b["groups"] if "groups" in b else b["ids"] // 4
            thickness = np.full(n, 0.0011)
            rate, base = 900, 7801
        results = {}
        for key, h in [("flat", np.zeros(n)), ("sag_lift", sag)]:
            cmds = np.column_stack([h, np.zeros(n), np.full(n, 0.65)])
            with ProcessPoolExecutor(max_workers=6) as pool:
                results[key] = np.array(
                    list(
                        pool.map(
                            run_one,
                            [
                                (p, g, a, t, rate, base)
                                for p, g, a, t in zip(props, groups, cmds, thickness)
                            ],
                        )
                    )
                )
        np.savez_compressed(BANK / f"{part}-geometry.npz", **results)
        out[part] = {key: val[:, :, 0].mean() for key, val in results.items()}
        if part == "published":
            out[part]["per_stock_sag_lift"] = (
                results["sag_lift"][:, :, 0].reshape(-1, 8).mean(1).tolist()
            )
    (D / "geometry.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
