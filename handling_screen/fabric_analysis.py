"""Leave-one-fabric-out prediction from weak-wind recordings."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

D = Path(__file__).resolve().parent


def rank(v):
    v = np.asarray(v)
    return np.array([(v < x).sum() + 0.5 * (v == x).sum() for x in v])


def spearman(x, y):
    return (
        float(np.corrcoef(rank(x), rank(y))[0, 1]) if np.ptp(x) and np.ptp(y) else None
    )


def measure(v):
    # Robustly reject isolated JPEG pixels: require five consecutive foreground pixels.
    a = v.astype("int16")
    r, g, b = a.transpose(3, 0, 1, 2)
    mask = ~((g - r > 14) & (g - b > 12))
    dense = (
        mask[..., 4:]
        & mask[..., 3:-1]
        & mask[..., 2:-2]
        & mask[..., 1:-3]
        & mask[..., :-4]
    )
    rows = np.arange(32, 99, 3)
    d = dense[:, rows, :]
    left = np.argmax(d, axis=2)
    right = 127 - np.argmax(d[:, :, ::-1], axis=2)
    valid = d.any(2) & (left > 0) & (right < 127)
    mid = (left + right) / 2
    # Motion judged on rows visible in every frame in the window.
    keep = valid.all(0)
    if keep.sum() < 4:
        envelope = np.nan
    else:
        boundaries = np.concatenate([left[:, keep], right[:, keep]], axis=1)
        envelope = np.percentile(
            np.percentile(boundaries, 95, axis=0)
            - np.percentile(boundaries, 5, axis=0),
            75,
        )
    # A front-view proxy for average deflection. A side-view angle cannot be recovered here.
    inside = mask[:, :, 40:88]
    hem = np.max(inside * np.arange(128)[None, :, None], axis=1)
    hem_depth = np.array([np.median(hem)])
    edges = np.stack([mid, right - left], axis=2)
    static = np.r_[edges[0].mean(0), edges[0].std(0), mid[0, -1] - mid[0, 0]]
    appearance = np.r_[
        static, np.percentile(v[0, 32:96, 48:80], (10, 50, 90), axis=(0, 1)).ravel()
    ]
    level = edges.reshape(len(v), -1)
    dif = np.abs(np.diff(v[:, 26:112:2, 20:108:2].astype(float), axis=0)).mean(
        (1, 2, 3)
    )
    motion = np.r_[
        np.nan_to_num(envelope), level.std(0).mean(), np.percentile(dif, (10, 50, 90))
    ]
    centered = edges - edges.mean(0)
    spectral = abs(np.fft.rfft(centered, axis=0))[1:13].mean((1, 2))
    return {
        "shape": static,
        "hem_depth": hem_depth,
        "appearance": appearance,
        "motion": motion,
        "ordered": np.r_[motion, spectral],
        "combined": np.r_[appearance, motion, spectral],
        "envelope": envelope,
        "clipped": 1 - keep.mean(),
    }


def fitted(x, y):
    # Fixed ridge strength and source-only normalization; one vote per physical fabric.
    out = []
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        mean = x[tr].mean(0)
        sd = np.maximum(x[tr].std(0), 0.05)
        z = (x[tr] - mean) / sd
        coef = np.linalg.solve(
            z.T @ z + len(z) * 0.5 * np.eye(z.shape[1]), z.T @ (y[tr] - y[tr].mean())
        )
        out.append(y[tr].mean() + ((x[i] - mean) / sd) @ coef)
    return np.array(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    labels = np.load(args.cache / "labels.npy")
    records = []
    sheets = Image.new("RGB", (6 * 128, 5 * 150), "white")
    draw = ImageDraw.Draw(sheets)
    for i in range(1, 31):
        row = []
        for wind in (1, 2, 3):
            v = np.load(args.cache / f"cloth{i:04d}_wind{wind}.mp4.npy")
            row.append([measure(w) for w in v])
            if wind == 3:
                x = ((i - 1) % 6) * 128
                y = ((i - 1) // 6) * 150
                sheets.paste(Image.fromarray(v[0, 0]), (x, y + 18))
                draw.text((x + 2, y + 2), f"Fabric {i:02d}", fill="black")
        records.append(row)
    # Store scores and metrics; the source recordings remain in the data cache.
    targets = {
        "log10_stiffness": np.array(
            [np.log10(labels[labels[:, 0] == i, 1].mean()) for i in range(1, 31)]
        ),
        "log10_area_weight": np.array(
            [np.log10(labels[labels[:, 0] == i, 2].mean()) for i in range(1, 31)]
        ),
    }
    env = np.array([[[w["envelope"] for w in wind] for wind in row] for row in records])
    for wi in (1, 2):
        targets["envelope_wind" + str(wi + 1)] = env[:, wi].mean(1)
    result = {"fabrics": 30, "window_spearman": {}, "scores": {}}
    for wi in range(3):
        good = np.isfinite(env[:, wi]).all(1)
        result["window_spearman"][str(wi + 1)] = {
            "valid": int(good.sum()),
            "rho": spearman(*env[good, wi].T),
        }
    for key, y in targets.items():
        good = np.isfinite(y)
        ys = y[good]
        baseline = np.array([np.mean(np.delete(ys, i)) for i in range(len(ys))])
        tab = {}
        for name in (
            "shared",
            "hem_depth",
            "shape",
            "appearance",
            "motion",
            "ordered",
            "combined",
        ):
            x = np.array(
                [
                    np.mean(
                        [w["shape" if name == "shared" else name] for w in row[0]], 0
                    )
                    for row in records
                ]
            )[good]
            pred = baseline if name == "shared" else fitted(x, ys)
            tab[name] = {
                "mae": abs(pred - ys).mean(),
                "rho": spearman(pred, ys) if name != "shared" else None,
            }
        # Wind two is an additional probe only when it differs from the target video.
        if key != "envelope_wind2":
            for subset, label in [((1,), "medium_probe"), ((0, 1), "weak_plus_medium")]:
                f = np.array(
                    [
                        np.concatenate(
                            [
                                np.mean([w["combined"] for w in row[i]], axis=0)
                                for i in subset
                            ]
                        )
                        for row in records
                    ]
                )[good]
                pred = fitted(f, ys)
                tab[label] = {"mae": abs(pred - ys).mean(), "rho": spearman(pred, ys)}
        if key.startswith("envelope"):
            weak = env[good, 0].mean(1)
            ok = np.isfinite(weak)
            observed = weak[ok]
            desired = ys[ok]
            prediction = []
            for i in range(len(desired)):
                train = np.arange(len(desired)) != i
                scale = np.dot(observed[train], desired[train]) / max(
                    1e-6, np.dot(observed[train], observed[train])
                )
                prediction.append(scale * observed[i])
            tab["proportional_weak_excursion"] = {
                "n": int(ok.sum()),
                "mae": abs(np.array(prediction) - desired).mean(),
                "rho": spearman(prediction, desired),
            }
        result["scores"][key] = {"n": int(good.sum()), "models": tab}
    sheets.save(args.cache / "real-fabric-contact-sheet.jpg", quality=85)
    (D / "real-fabric.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
