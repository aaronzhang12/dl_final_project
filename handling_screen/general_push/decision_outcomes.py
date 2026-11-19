"""Display successes and failures in proportion to the actual held-family decision outcomes."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bench import D, BANK, GOALS, SHAPES, setup, run
from evaluation import cost, score
from transfer_bank import ACTIONS


def outcomes():
    p = np.concatenate(
        [np.load(BANK / f"fresh-{i:02}.npz")["poses"] for i in range(len(SHAPES))]
    )
    choices = np.load(BANK / "fresh-conditioned-choices.npz")
    c, ok = cost(p)
    pick0 = choices["static-31"][:, None, :, None]
    pick1 = choices["pooled-31"][:, None, :, None]
    flags = (
        np.take_along_axis(ok, pick1, -1)[..., 0].astype(int) * 2
        + np.take_along_axis(ok, pick0, -1)[..., 0]
    )
    scores = [np.take_along_axis(c, a, -1)[..., 0] for a in (pick0, pick1)]
    gap = scores[0] - scores[1]
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.3), layout="constrained")
    names = [
        "Neither reached the goal",
        "Only the still-image choice succeeded",
        "Only the probe-informed choice succeeded",
        "Both reached the goal",
    ]
    report = []
    for k, ax in enumerate(axs.flat):
        mask = flags == k
        # Choose a trial near this group's median difference, independently of object identity.
        b, r, t = np.unravel_index(
            np.where(mask, abs(gap - np.median(gap[mask])), np.inf).argmin(), gap.shape
        )
        i, j = divmod(b, 8)
        case = setup(i, 40 + j)
        goal = GOALS[t]
        for lab, col, choice in [
            ("Initial image", "#b76437", pick0),
            ("Probe video", "#136e72", pick1),
        ]:
            a = choice[b, 0, t, 0]
            ep, frames = run(
                case, ACTIONS[a], 241331 + 100 * i + 2 * (40 + j) + r, capture=True
            )
            assert np.allclose(ep, p[b, r, a])
            pt = ep[:2] * 1000
            hd = np.array([np.cos(ep[2]), np.sin(ep[2])]) * 13
            ax.plot(frames[:, 0] * 1000, frames[:, 1] * 1000, color=col, label=lab)
            ax.arrow(
                *pt, *hd, color=col, width=0.6, head_width=3, length_includes_head=True
            )
        ax.add_patch(
            plt.Circle(goal[:2] * 1000, 20, fill=False, color="#70577c", linestyle="--")
        )
        ax.arrow(
            *(goal[:2] * 1000),
            *(13 * np.array([np.cos(goal[2]), np.sin(goal[2])])),
            color="#70577c",
            width=0.6,
            head_width=3,
            label="Goal heading",
        )
        ax.plot(0, 0, "o", color="#333", ms=4)
        ax.grid(alpha=0.15)
        ax.set_aspect("equal")
        obj = " ".join(SHAPES[i]["name"].split("_")[1:])
        ax.set_title(f"{names[k]}   ·   {mask.mean():.1%}", fontsize=11)
        ax.set_xlabel(f"{obj}   /   forward displacement (mm)", fontsize=9)
        ax.set_ylabel("Lateral (mm)", fontsize=9)
        ax.set_xlim(-6, max(ax.get_xlim()[1], 140))
        ax.set_ylim(min(ax.get_ylim()[0], -35), max(ax.get_ylim()[1], 35))
        report.append(
            dict(
                category=names[k],
                fraction=float(mask.mean()),
                example=[int(i), int(j), int(r), int(t)],
            )
        )
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle(
        "When did the nudges change the outcome?   ·   5,472 decisions, seed 31",
        fontsize=15,
    )
    fig.savefig(D / "decision-outcomes.png", dpi=155)
    plt.close(fig)
    subgroups = {}
    for label, subset in [
        ("uniform", np.arange(len(p)) % 8 < 2),
        ("fixed_density_gradient", np.arange(len(p)) % 8 >= 2),
    ]:
        subgroups[label] = {
            mode: np.mean(
                [
                    score(c, ok, choices[f"{mode}-{seed}"])[subset].mean(0)
                    for seed in (31, 67)
                ],
                axis=0,
            ).tolist()
            for mode in ("static", "endpoints", "pooled", "ordered", "shuffled")
        }
    (D / "decision-outcomes.json").write_text(
        json.dumps(
            dict(
                groups=report,
                tracked_subgroups=subgroups,
                metrics=["pose_cost_mm", "success_fraction"],
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    outcomes()
