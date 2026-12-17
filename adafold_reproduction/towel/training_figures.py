"""Show the planned grasps and actual matched flings on training towels."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from protocol import TARGET_PERCENT

PAPER = "#faf9f5"
INK = "#19343c"
MUTED = "#47616a"
CROP = (30, 55, 230, 205)
METHOD_LABELS = {
    "published": "Published FlingBot",
    "speed-075": "Fixed rule, 75% speed",
    "speed-100": "Fixed rule, 100% speed",
    "speed-125": "Fixed rule, 125% speed",
}


def lettering(draw, xy, value, size, bold=False, fill=INK):
    files = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "DejaVuSans-Bold.ttf"] if bold else [
        "/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"]
    for file in files:
        try:
            font = ImageFont.truetype(file, size)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default()
    draw.text(xy, value, font=font, fill=fill)


def load_frames(output, start, method):
    name = "cloth{:02d}-pose{}-repeat0-{}".format(start["cloth"], start["pose"], method)
    with np.load(output / "frames" / (name + ".npz"), allow_pickle=False) as a:
        return a["step"], a["rgb"]


def pickup_sheet(output, starts, destination):
    page = Image.new("RGB", (1060, 950), PAPER)
    draw = ImageDraw.Draw(page)
    lettering(draw, (20, 13), "Where did FlingBot choose to grasp?", 30, True)
    lettering(draw, (21, 58), "Blue rings mark the two planned points on the actual starting image. Each pair of columns shows one material.", 17)
    for start in starts:
        steps, frames = load_frames(output, start, "published")
        assert steps[0] == 0
        tile = Image.fromarray(frames[0]).crop(CROP).resize((244, 183), Image.Resampling.LANCZOS)
        overlay = ImageDraw.Draw(tile)
        if start["points"]:
            low, high = np.array(start["silhouette_bounds"])
            for point in start["points"]:
                pixel = low + (high - low) * point
                x, y = (pixel - CROP[:2]) * 244 / 200
                overlay.ellipse((x-5, y-5, x+5, y+5), outline="#5fe6ff", width=2)
        row = start["cloth"] // 2
        col = (start["cloth"] % 2) * 2 + start["pose"]
        x, y = 20 + col * 259, 94 + row * 214
        lettering(draw, (x, y), f'Material {start["cloth"] + 1}   ·   Fold {start["pose"] + 1}', 16, True)
        page.paste(tile, (x, y + 23))
    page.save(destination)


def matched_movie(output, start, destination):
    sequences = {m: load_frames(output, start, m) for m in METHOD_LABELS}
    common = sequences["published"][1][0]
    if any(not np.array_equal(frames[0], common) for _, frames in sequences.values()):
        raise ValueError("Opening images differ among methods")
    times = sorted({int(t) for steps, _ in sequences.values() for t in steps})
    pages = []
    for t in times:
        page = Image.new("RGB", (1110, 420), PAPER)
        draw = ImageDraw.Draw(page)
        lettering(draw, (18, 10), "Four swings from the same pickup", 28, True)
        lettering(draw, (19, 48), f'Material {start["cloth"]+1}, starting fold {start["pose"]+1}, first attempt. Same grasp points and offsets. Simulation step {t}.', 17)
        for j, (method, (steps, frames)) in enumerate(sequences.items()):
            x = 18 + j * 274
            index = np.searchsorted(steps, t, side="right") - 1
            done = t >= steps[-1]
            lettering(draw, (x, 96), METHOD_LABELS[method], 19, True)
            page.paste(Image.fromarray(frames[index]).crop(CROP).resize((255, 191), Image.Resampling.LANCZOS), (x, 128))
            value = start["outcomes"][method][0] if done else start["initial_coverage"]
            lettering(draw, (x, 328), f'{"Settled" if done else "At start"}: {value:.1f}% coverage', 16)
            draw.rectangle((x, 358, x+249, 367), fill="#dbe2df")
            draw.rectangle((x, 358, x+round(min(100, value)*2.49), 367), fill="#26776d")
            marker = x + round(TARGET_PERCENT * 2.49)
            draw.line((marker, 354, marker, 373), fill="#a84918", width=3)
        lettering(draw, (19, 387), "Orange line = 85% of the flat towel’s area in every view. Each finished swing holds its last image.", 16, fill=MUTED)
        pages.append(page)
    durations = [max(20, (b-a)*10) for a, b in zip(times, times[1:])] + [1800]
    pages[0].save(destination, save_all=True, append_images=pages[1:], duration=durations, loop=0)
    pages[-1].save(destination.with_suffix(".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    starts = json.loads(args.results.read_text())["starts"]
    pickup_sheet(args.output, starts, args.results.parent / "training-pickups.png")
    matched_movie(args.output, starts[0], args.results.parent / "matched-training-flings.gif")
