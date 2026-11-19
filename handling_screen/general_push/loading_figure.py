"""Four recorded outcomes for one mug, with the command and initial pose held fixed."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from bench import BANK, D, setup, render, run
from transfer_bank import ACTIONS
from crossed import cases


def run_figure():
    i = 10
    j = 40
    a = 0
    r = 0
    case = setup(i, j)
    spec = case[0]
    f = np.load(BANK / f"cross-{i:02}.npz")
    fig, axs = plt.subplots(2, 2, figsize=(8.6, 6.4), layout="constrained")
    for k, ax in enumerate(axs.flat):
        guess = list(cases(i))[k]
        mu = guess[-1]
        ep, motion = run(guess, ACTIONS[a], 791232 + 100 * i + r, capture=True)
        assert np.allclose(ep, f["poses"][k, r, a])
        size = 280
        span = 0.32
        im = render(spec, motion[-1], size=size, span=span, center=(0.065, 0))
        ax.imshow(im, extent=[-95, 225, -160, 160])
        ax.plot(motion[:, 0] * 1000, motion[:, 1] * 1000, color="#203045", lw=1.7)
        ax.scatter([0], [0], s=18, c="#203045")
        ax.set(
            xlim=(-38, 202),
            ylim=(-55, 110),
            xticks=[0, 50, 100, 150],
            yticks=[-50, 0, 50, 100],
        )
        ax.set_title(
            f'{"Uniform loading" if k<2 else "Fixed off-center loading"}  ·  friction {mu:.2f}',
            fontsize=10,
        )
        ax.set_xlabel(
            f"Final center ({ep[0]*1000:.0f}, {ep[1]*1000:.0f}) mm   ·   heading {np.rad2deg(ep[2]):+.0f}°",
            fontsize=9,
        )
        if not k % 2:
            ax.set_ylabel("Lateral displacement (mm)", fontsize=9)
    fig.suptitle(
        f"Same mug, same {ACTIONS[a,2]*1000:.0f} mm stroke   ·   path of object center",
        fontsize=15,
    )
    fig.savefig(D / "matched-loading.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    run_figure()
