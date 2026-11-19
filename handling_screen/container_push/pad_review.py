"""Show an underside intervention and its measured effect under the same push."""

import json
import math
import numpy as np
from PIL import Image, ImageDraw

from review import font
from pads import setup, FIRST_NEW
from simulator import D, execute, render


def main():
    # On the stacking cup, compare two opposite gradients using one ordinary center push.
    scan, v = FIRST_NEW, 60
    cmd = (0, 0, 0.110, 0.36)
    runs = []
    audit = []
    for layout in (3, 7):
        spec, mu, gradient, span = setup(scan, v, layout)
        pose, frames = execute(
            spec, 0, 1, 0, cmd, 264000 + scan * 1000 + v * 10, capture=True, pad_map=mu
        )
        runs.append((spec, mu, frames))
        audit.append(
            dict(
                layout=layout,
                pad_mu=mu.tolist(),
                center_mm=(np.array(pose[:2]) * 1000).tolist(),
                yaw_deg=float(np.rad2deg(pose[2])),
            )
        )
    images = []
    for t in range(21):
        im = Image.new("RGB", (892, 452), "#f3f0e9")
        d = ImageDraw.Draw(im)
        d.text(
            (15, 10),
            "Same empty cup, same push, opposite grip pattern",
            font=font(25, True),
            fill="#213c43",
        )
        d.text(
            (16, 49),
            "Four underside pads carry equal loads. Both cups have the same mass and average friction.",
            font=font(16),
            fill="#344c50",
        )
        for j, (spec, mu, frames) in enumerate(runs):
            x0 = 16 + j * 442
            d.text(
                (x0, 86),
                ["Grippier pads toward the top", "Grippier pads toward the bottom"][j],
                font=font(18, True),
                fill="#254247",
            )
            d.text((x0, 120), "Underside", font=font(14), fill="#435555")
            d.text((x0 + 103, 120), "Overhead camera", font=font(14), fill="#435555")
            cx, cy = x0 + 45, 229
            d.ellipse((cx - 42, cy - 42, cx + 42, cy + 42), outline="#879590", width=2)
            for value, (dx, dy) in zip(mu, [(27, 0), (-27, 0), (0, -27), (0, 27)]):
                shade = (
                    int(219 - 192 * value),
                    int(224 - 195 * value),
                    int(214 - 180 * value),
                )
                d.ellipse(
                    (cx + dx - 9, cy + dy - 9, cx + dx + 9, cy + dy + 9),
                    fill=shade,
                    outline="#5a6660",
                )
            cam = render(spec, frames[t], size=305, span=0.29, center=(0.055, 0))
            cam = cam.crop((0, 55, 305, 255))
            dcam = ImageDraw.Draw(cam)
            # The trace is a review overlay and does not enter the model.
            pts = [
                ((s[0] - 0.055) * 305 / 0.29 + 152.5, -s[1] * 305 / 0.29 + 97.5)
                for s in frames[: t + 1]
            ]
            if len(pts) > 1:
                dcam.line(pts, fill="#903a73", width=2)
            im.paste(cam, (x0 + 100, 149))
            val = math.degrees(frames[t, 2] - frames[0, 2])
            d.text(
                (x0 + 100, 359),
                f"Heading change {val:+.0f}°",
                font=font(18, True),
                fill="#213c43",
            )
        d.text(
            (16, 407),
            "Darker pad = higher local friction. Purple traces the cup center. Only the overhead view enters the model.",
            font=font(16),
            fill="#344c50",
        )
        images.append(im)
    images[0].save(
        D / "empty-cup.gif",
        save_all=True,
        append_images=images[1:],
        duration=[100] * 20 + [1200],
        loop=0,
    )
    images[-1].save(D / "empty-cup.png")
    (D / "cup-example.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
