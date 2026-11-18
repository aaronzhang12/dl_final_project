"""Export a matched-shell example from the same equations used for the benchmark."""

import argparse
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent


def traces():
    from package_inspection import simulate

    rows = []
    for k, c, gap in [(2.0, 0.24, 0.012), (80.0, 0.90, 0.030)]:
        settings = np.array([0.055, 0.155, 0.160, k, c, gap, 1700, 3.5, 50.0, 0.36])[
            :, None
        ]
        rows.append(
            np.stack(
                [
                    simulate(settings, mode, 19, 4000, record=True)[:, :, 0]
                    for mode in ("tap", "sweep", "handling")
                ]
            )
        )
    np.save(D / "matched-shell-traces.npy", rows)


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    v = np.load(D / "matched-shell-traces.npy")
    t = np.arange(v.shape[2]) / 4000
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    fig.suptitle(
        "Can a gentle test predict an impact inside a sealed package?",
        size=16,
        weight="bold",
    )
    colors = ["#0b6872", "#b75025"]
    ax = axes[0, 0]
    for j in range(2):
        y = 0.70 - 0.42 * j
        ax.add_patch(
            Rectangle((0.12, y - 0.08), 0.55, 0.18, fc="#edf1f3", ec="#44515c", lw=1.5)
        )
        ax.add_patch(Rectangle((0.31, y - 0.04), 0.11, 0.10, fc=colors[j]))
        ax.text(
            0.72,
            y + 0.01,
            ["Soft mount", "Firm mount"][j],
            va="center",
            color=colors[j],
            fontsize=10,
        )
    ax.text(0.12, 0.03, "Cutaway for explanation. Camera sees only the shell.", size=9)
    ax.set_title("Identical shells and insert masses", loc="left", fontsize=12)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for mode, ax, title in zip(
        range(3),
        [axes[0, 1], axes[1, 0], axes[1, 1]],
        ["Gentle tap", "Gentle frequency sweep", "Stronger handling pulse"],
    ):
        for j, col in enumerate(colors):
            y = v[j, mode, :, 0] * 1000 if mode < 2 else v[j, mode, :, 2]
            ax.plot(t, y, color=col, lw=1.8, label=["Soft mount", "Firm mount"][j])
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(
            "Shell displacement (mm)" if mode < 2 else "Internal contact force (N)"
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlim(0, 1.2)
    fig.savefig(D / "matched-shells.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("traces", "plot"))
    args = parser.parse_args()
    (traces if args.mode == "traces" else plot)()
