"""Plot the paired test effects in the locked placement metric."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bank import ART


def draw():
    r = json.loads((ART / "results.json").read_text())
    base = r["baseline"]
    p = r["paired"]
    panels = [
        (
            "Gain over the shared action",
            [
                (base, "ordered-tray", "Tray only"),
                (base, "ordered-nudge", "Nudge only"),
                (base, "ordered-both", "Both clips"),
            ],
        ),
        (
            "Additional gain",
            [
                ("ordered-nudge", "ordered-both", "Add tray to nudge (GRU)"),
                ("pooled-both", "ordered-both", "Ordered vs pooled (both)"),
                ("shuffle-both", "ordered-both", "Ordered vs shuffled (both)"),
                ("tracked-both", "ordered-both", "Ordered vs tracked (both)"),
            ],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.9), layout="constrained")
    for ax, (title, rows) in zip(axes, panels):
        ax.axvline(0, color="#777777", lw=1)
        for i, (a, b, label) in enumerate(rows):
            x, lo, hi = p[a + " minus " + b]["all"]
            y = len(rows) - i
            color = "#226a71" if lo > 0 else "#b96345" if hi < 0 else "#586479"
            ax.errorbar(
                x, y, xerr=[[x - lo], [hi - x]], fmt="o", color=color, capsize=4, ms=6
            )
            ax.annotate(
                f"{x:+.2f}",
                (x, y),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.set_yticks(range(len(rows), 0, -1), [row[2] for row in rows])
        ax.grid(axis="x", alpha=0.15)
        ax.set_title(title, pad=15, fontsize=12)
        ax.set_ylim(0.5, len(rows) + 0.65)
        ax.set_xlabel("Reduction in executed pose error (mm)")
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("First-push placement on 80 held-out container exteriors", fontsize=15)
    fig.savefig(ART / "paired-effects.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw()
