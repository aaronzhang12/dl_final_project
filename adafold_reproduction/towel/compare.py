"""Show two actual Oscar executions side by side, aligned by simulation step."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from protocol import SPEED, TARGET_PERCENT


def label(method):
    return (
        "Published FlingBot controller"
        if method == "published"
        else "Training choice: {:.0f}% of published swing speed".format(
            100 * SPEED[method]
        )
    )


def compare(output, cloth, pose, repeat, destination):
    split = "training" if cloth < 8 else "development"
    max_repeats = 2 if split == "training" else 6
    if not 0 <= cloth < 14 or pose not in (0, 1) or not 0 <= repeat < max_repeats:
        raise ValueError("Choose a planned towel, starting fold and attempt")
    shared = json.loads((output / "single-motion-from-training.json").read_text())[
        "method"
    ]
    records, sequences = [], []
    for method in ("published", shared):
        name = "cloth{:02d}-pose{}-repeat{}-{}".format(cloth, pose, repeat, method)
        record = json.loads((output / "measurements" / (name + ".json")).read_text())
        if (
            record["method"] != method
            or record["id"] != name
            or record["split"] != split
        ):
            raise ValueError("The saved execution does not match the requested towel, fold and attempt")
        with np.load(
            str(output / "frames" / (name + ".npz")), allow_pickle=False
        ) as archive:
            steps, rgb = archive["step"], archive["rgb"]
        if (
            len(steps) != len(rgb)
            or steps[0] != 0
            or steps[-1] != record["steps"]
            or np.any(np.diff(steps) < 0)
        ):
            raise ValueError("The saved frames do not match the measured execution")
        records.append(record)
        sequences.append((steps, rgb))
    a, b = records
    match = (
        "start_hash",
        "grasp_hash",
        "plan",
        "checkpoint_sha256",
        "experiment_commit",
        "initial_coverage",
        "flat_area_m2",
    )
    if any(a[k] != b[k] for k in match) or not np.array_equal(
        sequences[0][1][0], sequences[1][1][0]
    ):
        raise ValueError(
            "The two executions have different starting conditions or images"
        )
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    instants = sorted(set(int(step) for steps, _ in sequences for step in steps))
    panels = []
    for time in instants:
        page = Image.new("RGB", (736, 397), "#faf9f5")
        draw = ImageDraw.Draw(page)
        draw.text(
            (12, 8),
            "{} towel {}   |   Starting fold {}   |   Attempt {}   |   Simulation step {}".format(
                split.capitalize(), cloth, pose + 1, repeat + 1, time
            ),
            font=font,
            fill="#11333c",
        )
        for i, ((steps, frames), record) in enumerate(zip(sequences, records)):
            x = 12 + i * 364
            frame = max(0, np.searchsorted(steps, time, side="right") - 1)
            page.paste(Image.fromarray(frames[frame]), (x, 63))
            draw.text((x, 39), label(record["method"]), font=font, fill="#11333c")
            done = time >= record["steps"]
            value = record["coverage"] if done else record["initial_coverage"]
            prefix = "Settled" if done else "At start"
            draw.text(
                (x, 324),
                "{} coverage: {:.1f}%".format(prefix, value),
                font=font,
                fill="#11333c",
            )
            draw.rectangle((x, 354, x + 256, 364), fill="#dae3e1")
            draw.rectangle(
                (x, 354, x + round(256 * min(value, 100) / 100), 364), fill="#238171"
            )
            goal = x + round(256 * TARGET_PERCENT / 100)
            draw.line((goal, 348, goal, 370), fill="#a84a13", width=3)
            draw.text(
                (x, 375),
                "Orange line = 85% of flat towel area",
                font=font,
                fill="#11333c",
            )
        panels.append(page)
    # Each time difference represents the same number of physics steps on both sides.
    durations = [max(20, (v - u) * 7) for u, v in zip(instants, instants[1:])] + [1800]
    panels[0].save(
        destination,
        save_all=True,
        append_images=panels[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Experiment output directory from Oscar"
    )
    parser.add_argument("cloth", type=int, choices=range(14))
    parser.add_argument("pose", type=int, choices=(0, 1))
    parser.add_argument("repeat", type=int, choices=range(6))
    parser.add_argument("destination", type=Path, help="Output GIF")
    opts = parser.parse_args()
    compare(opts.output, opts.cloth, opts.pose, opts.repeat, opts.destination)
