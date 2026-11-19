"""Render paired MP4s directly at 1920 x 1080, with overlays added after simulation."""

import os
import shutil
import subprocess
import sys
import time
import json
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from physics import (
    FULL,
    OLD,
    OUT,
    camera,
    metrics,
    objects,
    p,
    poly,
    rollout,
    rotate,
    seed,
)


def font(px):
    for name in ("/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            pass
    return ImageFont.load_default()


def writer(path, w, h, fps):
    ff = shutil.which("ffmpeg")
    if ff:
        cmd = [
            ff,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
    else:
        py = os.environ.get("VIDEO_PYTHON", sys.executable)
        code = """import cv2,sys,numpy as np
w,h,fps=map(int,sys.argv[2:]); out=cv2.VideoWriter(sys.argv[1],cv2.VideoWriter_fourcc(*'avc1'),fps,(w,h))
assert out.isOpened()
while True:
 data=sys.stdin.buffer.read(w*h*3)
 if not data:break
 out.write(cv2.cvtColor(np.frombuffer(data,np.uint8).reshape(h,w,3),cv2.COLOR_RGB2BGR))
out.release()"""
        cmd = [py, "-c", code, str(path), str(w), str(h), str(fps)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def outline(obj, xy, yaw, size, z):
    v, proj = camera(size)
    pts = rotate(poly(obj), yaw) + xy
    xyz = np.column_stack([pts, np.full(len(pts), z), np.ones(len(pts))])
    screen = xyz @ np.array(v).reshape(4, 4) @ np.array(proj).reshape(4, 4)
    w, h = size
    q = (1 + screen[:, :2] / screen[:, 3, None] * [1, -1]) * [w / 2, h / 2]
    return [tuple(pt) for pt in q] + [tuple(q[0])]


def movie(name, title, obj, reset, goal, arms):
    before = time.perf_counter()
    size = (960, 1080)
    fps = 24
    clips = []
    for label, mode, cmd in arms:
        duration = 0.60 if mode == "nudge" else cmd[3] + 0.45
        pose, rgb, meta = rollout(
            obj, reset, cmd, mode, size, round(duration * fps) + 1
        )
        end = metrics(obj, pose, goal)
        clips.append((label, pose, rgb, meta, end))
    file = OUT / (name + ".mp4")
    proc = writer(file, 1920, 1080, fps)
    frames = max(len(c[2]) for c in clips)
    for t in range(frames + 30):
        canvas = Image.new("RGB", (1920, 1080))
        for i, (label, pose, rgb, meta, end) in enumerate(clips):
            panel = Image.fromarray(rgb[min(t, len(rgb) - 1)])
            d = ImageDraw.Draw(panel)
            start = np.array(meta["start"])
            h = 2 * obj[3]
            dest = start[:2] + goal[:2] / 1000
            for xy, yaw, col in [
                (start[:2], meta["initial_heading"], "#dedbd5"),
                (dest, meta["yaw"] + np.deg2rad(goal[2]), "#f7b536"),
            ]:
                d.line(outline(obj, xy, yaw, size, h), fill=col, width=4)
            done = t >= len(rgb) - 1
            if done:
                d.line(
                    outline(
                        obj, np.array(meta["final"])[:2], meta["final_heading"], size, h
                    ),
                    fill="#40e6bd",
                    width=4,
                )
            d.rectangle((0, 0, 960, 150), fill="#152b38")
            d.text((34, 23), title, font=font(33), fill="white")
            d.text((34, 88), label, font=font(34), fill="#a4e8db")
            d.rectangle((0, 926, 960, 1080), fill="#152b38")
            d.text((30, 944), "Start", font=font(27), fill="#dedbd5")
            d.text((133, 944), "Goal", font=font(27), fill="#f7b536")
            d.text((230, 944), "Final pose", font=font(27), fill="#40e6bd")
            d.text(
                (30, 1000),
                f"Executed error  {end[0]:.1f} mm" if done else f"Time  {t/fps:.2f} s",
                font=font(34),
                fill="white",
            )
            canvas.paste(panel, (960 * i, 0))
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return dict(
        file=file.name,
        seconds_wall=time.perf_counter() - before,
        frames=frames + 30,
        errors=[c[-1].tolist() for c in clips],
    )


if __name__ == "__main__":
    p.connect(p.DIRECT)
    result = movie(
        "pilot-interactions",
        "Development  /  same loaded container",
        objects(71004)[1],
        seed(71004, 21),
        OLD[1],
        [("Off-center nudge", "nudge", None), ("Full-length push", "stroke", FULL)],
    )
    (OUT / "render-profile.json").write_text(json.dumps(result, indent=2))
