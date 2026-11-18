"""Cross-family evaluation. All triangle and chamfered objects are withheld during fitting."""

from confirm import D, np, moments, predict, pixels, neural, json
from PIL import Image, ImageDraw


def main():
    dev = np.load(D / "runs.npz")
    test = np.load(D / "novel.npz")
    a, b = dev["clips"], test["clips"]
    m = np.concatenate([moments(a), moments(b)])
    xt, xe = pixels(a), pixels(b)
    tr = np.arange(len(m)) < len(a)
    te = ~tr
    n = len(b)
    results = {}
    for task in ("push", "tray"):
        raw = np.concatenate(
            [(d["pushes"] if task == "push" else d["trays"]) for d in (dev, test)]
        )
        y = (
            raw[..., 0] * 1000
            if task == "push"
            else raw[..., 1] + 2 * (raw[..., 0] > 0.020)
        )
        results[task] = {}
        picks = {
            "shared": np.full((n, 2), y[tr].mean((0, 1)).argmin()),
            "oracle": y[te, ::-1].argmin(-1),
        }
        for name, f in [
            ("static", m[:, :, 0, 0]),
            ("extrema", np.concatenate([m.max(-2), m.min(-2)], -1)),
            ("both", m),
        ]:
            picks[name] = predict(f, y.mean(1), tr, te, "mlp")
        for mode in ("static", "pooled", "ordered"):
            for seed in (31, 67):
                picks[mode + str(seed)] = neural(
                    xt, xe, y[tr].mean(1), y.shape[-1], mode, seed
                )
        for name, idx in picks.items():
            cost = y[te][np.arange(n)[:, None], np.arange(2), idx]
            base = y[te][np.arange(n)[:, None], np.arange(2), picks["static"]]
            gains = (base - cost).reshape(-1, 4, 2).mean((1, 2))
            results[task][name] = {
                "cost": cost.mean(),
                "gain_ci": np.percentile(
                    np.random.default_rng(149)
                    .choice(gains, (5000, len(gains)))
                    .mean(1),
                    [2.5, 97.5],
                ).tolist(),
            }
    (D / "novel.json").write_text(json.dumps(results, indent=2) + "\n")
    img = Image.new("RGB", (6 * 96, 2 * 120), "white")
    for row, j in enumerate([4, 0]):
        ImageDraw.Draw(img).text(
            (4, row * 120 + 3),
            "Unseen shape: "
            + ("triangle" if test["objects"][j, 0] == 3 else "chamfered parcel"),
            fill="black",
        )
        for k, frame in enumerate(b[j, 0, 0, ::2]):
            img.paste(Image.fromarray(frame).resize((96, 96)), (96 * k, row * 120 + 20))
    img.save(D / "novel-probes.png")


if __name__ == "__main__":
    main()
