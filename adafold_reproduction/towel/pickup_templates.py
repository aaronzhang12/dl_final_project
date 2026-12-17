"""Place two proposed grasp templates on training photos, without running a fling."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from training_figures import INK, MUTED, PAPER, lettering, load_frames


def template_pixels(bounds, second_hand_depth):
    """Return two (column, row) targets. Depth is a fraction of the visible long side."""
    low, high = np.asarray(bounds)
    width, height = high - low
    if not 0 <= second_hand_depth <= 1 or min(width, height) <= 0:
        raise ValueError("Expected a visible rectangle and a depth between zero and one")
    # For the two upright layouts, use the top short edge if tall, right edge if wide.
    # One hand stays 15% inward. The two crosswise positions are always 20% and 80%.
    if height > width:
        relative = np.array([[0.20, 0.15], [0.80, second_hand_depth]])
    else:
        relative = np.array([[0.85, 0.20], [1 - second_hand_depth, 0.80]])
    return low + relative * (high - low)


def illustrate(output, starts, destination):
    page = Image.new("RGB", (890, 665), PAPER)
    draw = ImageDraw.Draw(page)
    lettering(draw, (20, 13), "Changing one pickup point on the same towel", 29, True)
    lettering(draw, (21, 55), "Proposed targets on actual starting images. These two alternatives have not been executed.", 17)
    lettering(draw, (21, 90), "Blue = hand that stays at the same point. Orange = hand whose pickup depth can change.", 17, fill=MUTED)
    lettering(draw, (22, 138), "Both points 15% inward", 20, True)
    lettering(draw, (464, 138), "Move the orange point to 65% inward", 20, True)
    for start in starts:
        _, frames = load_frames(output, start, "published")
        frame = frames[0]
        for j, depth in enumerate((0.15, 0.65)):
            pixels = template_pixels(start["silhouette_bounds"], depth)
            for u, v in np.rint(pixels).astype(int):
                if int(frame[v, u, 0]) - int(frame[v, u, 1]) <= 15:
                    raise ValueError("A proposed grasp fell outside the visible towel")
            if start["cloth"] != 0:
                continue
            # Use identical crop and scale in both columns for this start.
            lo, hi = np.array(start["silhouette_bounds"])
            center = (lo + hi) / 2
            left, top = np.rint(center - [71, 49]).astype(int)
            tile = Image.fromarray(frame).crop((left, top, left+142, top+98)).resize((286, 197), Image.Resampling.LANCZOS)
            pen = ImageDraw.Draw(tile)
            for pixel, color in zip(pixels, ("#62e4ff", "#ffb334")):
                x, y = (pixel - [left, top]) * np.array([286/142, 197/98])
                pen.ellipse((x-7, y-7, x+7, y+7), outline=color, width=3)
            x, y = 22+442*j, 178+225*start["pose"]
            page.paste(tile, (x,y))
            lettering(draw, (x, y+198), f'Material 1, starting fold {start["pose"]+1}', 15, fill=INK)
    lettering(draw, (21, 635), "Depth is measured along the long side, starting from the top short edge on fold 1 and the right short edge on fold 2.", 15)
    page.save(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    records = json.loads(args.results.read_text())["starts"]
    illustrate(args.output, records, args.results.parent / "proposed-pickup-locations.png")
