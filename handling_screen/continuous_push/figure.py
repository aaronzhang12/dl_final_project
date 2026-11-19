"""Plot the frozen study's paired comparisons and practice curves."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from physics import OUT


def draw():
    r = json.loads((OUT / "results.json").read_text())
    shared = json.loads((OUT / "freeze.json").read_text())["shared"]
    conservative = json.loads((OUT / "shared-check.json").read_text())["conservative"]
    fig, (ax, ef) = plt.subplots(
        1,
        2,
        figsize=(12, 4.7),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.25]},
    )
    for m, c, mark, label in (
        (shared, "#515870", "s", "Shared, 512"),
        ("nudge-video", "#148075", "o", "Nudge video, 512"),
        ("full-video", "#ae5526", "^", "Full-push video, 512"),
    ):
        ax.plot(
            [0, 2, 5],
            [
                r["placement"][m][str(k)]["512"]["continuous"]["error_mm"]
                for k in (0, 2, 5)
            ],
            color=c,
            marker=mark,
            lw=2,
            label=label,
        )
    ax.plot(
        [0, 2, 5],
        [conservative[str(k)]["actual"] for k in (0, 2, 5)],
        color="#796888",
        marker="d",
        linestyle="--",
        lw=2,
        label="Shared, 64 selected on validation",
    )
    ax.set(
        xticks=[0, 2, 5],
        xlabel="Additional practice pushes",
        ylabel="Executed pose error (mm)",
        title="Placement after practice",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    rows = [
        ("Shared, 64 → 512", r["bank"][shared]["0"]["paired_mm"]),
        ("Nudge, 64 → 512", r["bank"]["nudge-video"]["0"]["paired_mm"]),
        (
            "Best shared → nudge, 0 practice",
            conservative["0"]["gain_from_nudge"],
        ),
        (
            "Best shared → nudge, 2 practice",
            conservative["2"]["gain_from_nudge"],
        ),
        (
            "Best shared → nudge, 5 practice",
            conservative["5"]["gain_from_nudge"],
        ),
        (
            "Nudge → full video, 0 practice",
            [-r["paired"]["0"]["full_to_nudge"][j] for j in (0, 2, 1)],
        ),
    ]
    ef.axvline(0, color="#858585", lw=1)
    for i, (label, (x, lo, hi)) in enumerate(rows):
        ef.errorbar(
            x,
            len(rows) - 1 - i,
            xerr=[[x - lo], [hi - x]],
            color="#286b73",
            fmt="o",
            capsize=3,
        )
    ef.set_yticks(np.arange(len(rows))[::-1], [s for s, v in rows])
    ef.set(
        xlabel="Reduction in executed error (mm)",
        title="Paired differences with 95% intervals",
        ylim=(-0.6, len(rows) - 0.4),
    )
    ef.grid(axis="x", alpha=0.2)
    for a in (ax, ef):
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "placement.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw()
