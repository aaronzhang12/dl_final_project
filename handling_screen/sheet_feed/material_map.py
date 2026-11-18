"""Locate the synthetic and publication-derived stocks in the same probe space."""

import os
import numpy as np
from sheet import BANK, D

os.environ.setdefault("MPLCONFIGDIR", str(BANK / "matplotlib"))
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def read(name):
    b = np.load(BANK / f"{name}.npz")
    p = b["props"]
    rgb = b["clips"][:, 0].astype(np.int16)
    mask = (rgb[..., 1] - rgb[..., 2] > 12) & (rgb[..., 1] - rgb[..., 0] > 22)
    area = mask.sum((-2, -1))
    yy = np.indices(mask.shape[-2:])[0]
    centers = (mask * yy).sum((-2, -1)) / area.clip(1)
    last = area.shape[1] - 1 - (area[:, ::-1] > 0).argmax(1)
    sag = (centers[np.arange(len(p)), last] - centers[:, 0]) / (565 / 2) * 1000
    return p[:, 1] * 9.81 * p[:, 0] ** 3 / p[:, 4], sag


def main():
    fig, ax = plt.subplots(figsize=(8.4, 4.0), layout="constrained")
    for dataset, label, color, marker in [
        ("source", "Synthetic source stocks", "#8ba6a3", "o"),
        ("published", "Publication-derived stocks", "#964b2e", "D"),
    ]:
        x, y = read(dataset)
        ax.scatter(
            x,
            y,
            s=22 if dataset == "source" else 41,
            c=color,
            alpha=0.72,
            marker=marker,
            label=label,
            linewidths=0.4,
            edgecolors="white",
        )
        if dataset == "published":
            for i, label, offset in [
                (0, "Paperboard", (12, 9)),
                (24, "Copy paper, MD", (4, -14)),
                (26, "Copy paper, CD", (5, 7)),
                (28, "Sack paper, MD", (6, -13)),
            ]:
                ax.annotate(
                    label,
                    (x[i], y[i]),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=8,
                )
    ax.set_xscale("log")
    ax.set(
        xlabel="Gravity relative to bending rigidity  (linear density × g × length³ / EI)",
        ylabel="Tip drop in sag probe (mm)",
        title="The source population and commercial stocks bend differently",
    )
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.savefig(D / "stock-map.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
