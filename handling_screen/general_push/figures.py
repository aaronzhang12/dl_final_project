"""Figures from recorded endpoints and replays of the selected motions."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from bench import BANK, D, GOALS, PROBES, setup, render, run
from transfer_bank import ACTIONS
from measured import FRACTION, LEVEL


def physical():
    y = np.load(BANK / "square.npz")["poses"]
    mu = np.nanmean(y, 2)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax, z, title, unit, cmap in zip(
        axs,
        [-mu[:, :, 1], np.rad2deg(mu[:, :, 2])],
        ["Forward travel", "Change in heading"],
        ["mm", "degrees"],
        ["viridis", "RdBu_r"],
    ):
        val = np.max(abs(z))
        kw = {"vmin": -val, "vmax": val} if unit == "degrees" else {}
        im = ax.pcolormesh(
            np.rad2deg(LEVEL), FRACTION, z, shading="nearest", cmap=cmap, **kw
        )
        ax.set(
            xlabel="Approach angle relative to normal (degrees)",
            ylabel="Contact position along face",
            title=title,
            yticks=[0, 0.25, 0.5, 0.75, 1],
        )
        ax.axvline(0, color="white", alpha=0.45, linewidth=0.8)
        fig.colorbar(im, ax=ax, label=unit)
    fig.suptitle("One square on plywood  ·  34,089 measured robot pushes", fontsize=15)
    fig.savefig(D / "physical-grid.png", dpi=155)
    plt.close(fig)


def font(size, bold=False):
    return ImageFont.truetype(
        font_manager.findfont(
            font_manager.FontProperties(
                family="DejaVu Sans", weight="bold" if bold else "normal"
            )
        ),
        size,
    )


def movie(i, j=7):
    b = 40 + j
    setup_i = setup(i, b)
    spec = setup_i[0]
    name = "Mustard bottle" if i == 4 else "Mug"
    goal = GOALS[-1]
    row = i * 8 + j
    sel = np.load(BANK / "fresh-conditioned-choices.npz")
    cols = []
    for h, cmd in enumerate(PROBES):
        end, states = run(setup_i, cmd, 131402 + 100 * i + 3 * b + h, capture=True)
        cols.append((cmd, end, states))
    for label in ["static-31", "pooled-31"]:
        action = sel[label][row, -1]
        cmd = ACTIONS[action]
        end, states = run(setup_i, cmd, 241331 + 100 * i + 2 * b, capture=True)
        expected = np.load(BANK / f"fresh-{i:02}.npz")["poses"][j, 0, action]
        assert np.allclose(end, expected)
        cols.append((cmd, end, states))

    def line(d, xy, s, size=16, bold=False, fill="#202b35"):
        d.text(xy, s, font=font(size, bold), fill=fill)

    imgs = []
    for phase in (0, 1):
        for frame in range(18):
            im = Image.new("RGB", (766, 493), "#f8f8f5")
            d = ImageDraw.Draw(im)
            line(d, (18, 11), name + "   /   Goal-directed pushing", 24, True)
            line(
                d,
                (18, 47),
                (
                    "Two short observations"
                    if phase == 0
                    else "Two policies choose a push for the same goal"
                ),
                18,
                True,
            )
            line(
                d,
                (18, 77),
                (
                    "Each nudge begins from the same pose."
                    if phase == 0
                    else "Goal   120 mm forward, 20 mm sideways, 25° counterclockwise."
                ),
                15,
            )
            for col in (0, 1):
                idx = 2 * phase + col
                cmd, end, s = cols[idx]
                x = 18 + 375 * col
                title = (
                    ["Nudge 1  ·  lower contact", "Nudge 2  ·  upper contact"]
                    if not phase
                    else ["Initial image only", "Watched both nudges"]
                )[col]
                line(d, (x, 106), title, 17, True)
                panel = render(
                    spec,
                    s[frame],
                    size=265,
                    span=0.325,
                    center=(0.055, 0),
                    goal=goal if phase else None,
                )
                im.paste(panel, (x, 138))
                line(
                    d,
                    (x, 413),
                    f"Stroke {1000*cmd[2]:.0f} mm   ·   mean speed {cmd[3]:.2f} m/s",
                    13,
                )
                if phase:
                    err = np.linalg.norm(end[:2] - goal[:2]) * 1000
                    yaw = abs(np.rad2deg(np.angle(np.exp(1j * (end[2] - goal[2])))))
                    line(
                        d,
                        (x, 437),
                        f"Final error   {err:.0f} mm   /   {yaw:.0f}°",
                        15,
                        True,
                    )
                else:
                    line(
                        d,
                        (x, 437),
                        f"Contact offset {cmd[0]:+.2f}   /   angle {np.rad2deg(cmd[1]):+.0f}°",
                        14,
                    )
            line(
                d,
                (18, 470),
                "Top view   ·   rust = fingertip   ·   gold = object heading marker   ·   purple = target pose",
                13,
            )
            imgs.append(im)
    stem = "mustard" if i == 4 else "mug"
    imgs[0].save(
        D / f"{stem}-push.gif",
        save_all=True,
        append_images=imgs[1:],
        duration=[130] * 17 + [850] + [130] * 17 + [1800],
        loop=0,
        optimize=False,
    )
    imgs[-1].save(D / f"{stem}-endpoint.png")


def comparisons():
    paths = ["conditioned-results.json", "pixel-conditioned.json", "color-moments.json"]
    files = [json.loads((D / f).read_text())["fresh"] for f in paths]
    modes = ["static", "endpoints", "pooled", "ordered", "shuffled"]
    xs = np.arange(len(modes))
    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    for k, v in enumerate(files):
        bars = np.array(
            [
                [v["selectors"][f"{m}-{s}"]["mean"][1] * 100 for m in modes]
                for s in (31, 67)
            ]
        )
        xx = xs + (k - 1) * 0.26
        ax.bar(
            xx,
            bars.mean(0),
            0.25,
            color=["#216a70", "#cf8447", "#806c9d"][k],
            label=["Image tracking", "Downsampled pixels", "Spatial color moments"][k],
        )
        ax.plot(xx, bars.T, ".", color="#303030", markersize=4)
    ax.axhline(
        files[0]["opposite_repeat_oracle"]["mean"][1] * 100,
        color="#555",
        linestyle="--",
        linewidth=1,
        label="Best action on a separate repeat",
    )
    ax.set(
        xticks=xs,
        xticklabels=[
            "Still",
            "Final frames",
            "Mean pooled",
            "Ordered GRU",
            "Shuffled GRU",
        ],
        ylabel="Goals reached (%)",
        ylim=(0, 91),
        title="New object families, fresh builds and 48 unseen commands",
    )
    ax.legend(loc="upper left", ncols=2, fontsize=8)
    ax.grid(axis="y", alpha=0.18)
    fig.savefig(D / "transfer-results.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    physical()
    for i in (4, 10):
        movie(i)
    if (D / "pixel-conditioned.json").exists():
        comparisons()
