"""Compare the visible silhouettes, nominal low-height collision hulls, and success on new scans."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from new_shapes import register, NAMES
from outlines import boundary
from bench import D, SHAPES, setup, render


def run(corrected):
    register()
    results = json.loads(
        (
            D / ("section-results.json" if corrected else "extra-results.json")
        ).read_text()
    )["tracked"]["selectors"]
    vals = {
        m: np.mean(
            [np.asarray(results[f"{m}-{seed}"]["by_shape"])[:, 1] for seed in (31, 67)],
            axis=0,
        )
        for m in ("static", "pooled")
    }
    fig, axes = plt.subplots(2, 4, figsize=(10, 6.5), layout="constrained")
    for k, ax in enumerate(axes.flat):
        i = 19 + k
        spec = setup(i, 40)[0]
        span = SHAPES[i]["sprite_span_m"] * spec[1] * 1.15
        state = [0, 0, 0] + [np.nan] * 5 + [0, 0]
        pic = render(spec, state, size=180, span=span, center=(0, 0))
        ax.imshow(pic, extent=[-span / 2, span / 2, -span / 2, span / 2])
        hull = spec[2]
        ring = np.vstack([hull, hull[:1]])
        ax.plot(
            ring[:, 0],
            ring[:, 1],
            color="#b64c35",
            lw=1.1,
            linestyle=":" if corrected else "-",
        )
        if corrected:
            for loop in boundary(i, 40).rings:
                poly = np.vstack([loop, loop[:1]])
                ax.plot(poly[:, 0], poly[:, 1], color="#173f5a", lw=1.25)
        ax.set_title(" ".join(NAMES[k].split("_")[1:]).capitalize(), fontsize=12)
        ax.set_xlabel(
            f"Still {vals['static'][k]:.0%}   /   nudges {vals['pooled'][k]:.0%}",
            fontsize=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        (
            "Low-height scan boundaries   ·   solid = corrected   /   dotted = original"
            if corrected
            else "Initial approximation   ·   convex boundary in red"
        ),
        fontsize=15,
    )
    fig.get_layout_engine().set(h_pad=0.12, hspace=0.11)
    fig.savefig(D / ("new-objects.png" if corrected else "convex-objects.png"), dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    run(False)
    run(True)
