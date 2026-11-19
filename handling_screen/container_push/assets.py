"""Derive a low-push-height hull and a top-view height image from each YCB scan."""

import argparse
import hashlib
import json
import tarfile
from urllib.request import urlretrieve
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

D = Path(__file__).resolve().parent
BANK = D.parent / "data" / "container-push"
NAMES = (
    "002_master_chef_can",
    "003_cracker_box",
    "004_sugar_box",
    "005_tomato_soup_can",
    "006_mustard_bottle",
    "009_gelatin_box",
    "010_potted_meat_can",
    "019_pitcher_base",
    "021_bleach_cleanser",
    "024_bowl",
    "025_mug",
)
EXTRA = ("007_tuna_fish_can", "008_pudding_box", "022_windex_bottle")
PAD_SCANS = ("065-e_cups", "029_plate", "027_skillet")
FINAL_SCANS = ("065-a_cups", "028_skillet_lid")
HOLDOUT = {4, 7, 10}


def build(name):
    path = BANK / (name + ".tgz")
    with tarfile.open(path) as archive:
        raw = archive.extractfile(f"{name}/google_16k/textured.obj")
        verts, faces = [], []
        for line in raw:
            if line.startswith(b"v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith(b"f "):
                faces.append([int(x.split(b"/")[0]) - 1 for x in line.split()[1:4]])
    v, f = np.array(verts), np.array(faces)
    z = v[:, 2]
    height = (z - z.min()) / z.ptp()
    slice_xy = v[(height > 0.12) & (height < 0.25), :2]
    center = (slice_xy.min(0) + slice_xy.max(0)) / 2
    slice_xy -= center
    v[:, :2] -= center
    angle = np.arange(24) * np.pi / 12
    ix = np.argmax(slice_xy @ np.array([np.cos(angle), np.sin(angle)]), axis=0)
    hull = slice_xy[list(dict.fromkeys(ix))]
    span = 2 * np.max(abs(v[:, :2])) * 1.04
    im = Image.new("RGBA", (160, 160))
    d = ImageDraw.Draw(im)
    coords = v[:, :2] * [160 / span, -160 / span] + 80
    levels = height[f].mean(1)
    for face in levels.argsort():
        k = levels[face]
        color = tuple(int(x) for x in (32 + k * 54, 87 + k * 79, 103 + k * 77)) + (255,)
        d.polygon([tuple(p) for p in coords[f[face]]], fill=color)
    im.save(BANK / (name + ".png"))
    return dict(
        name=name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        height_m=float(z.ptp()),
        sprite_span_m=span,
        hull=hull.tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--download", action="store_true", help="fetch missing public YCB archives"
    )
    args = parser.parse_args()
    BANK.mkdir(parents=True, exist_ok=True)
    catalog = D / "shapes.json"
    expected = (
        {row["name"]: row["sha256"] for row in json.loads(catalog.read_text())}
        if catalog.exists()
        else {}
    )
    for name in NAMES + EXTRA + PAD_SCANS + FINAL_SCANS:
        archive = BANK / (name + ".tgz")
        if args.download and not archive.exists():
            tmp = archive.with_suffix(".part")
            urlretrieve(
                f"https://ycb-benchmarks.s3.amazonaws.com/data/google/{name}_google_16k.tgz",
                tmp,
            )
            if (
                name in expected
                and hashlib.sha256(tmp.read_bytes()).hexdigest() != expected[name]
            ):
                raise ValueError(f"Unexpected scan archive for {name}")
            tmp.replace(archive)
        if (
            name in expected
            and hashlib.sha256(archive.read_bytes()).hexdigest() != expected[name]
        ):
            raise ValueError(f"Unexpected scan archive for {name}")
    props = [build(name) for name in NAMES + EXTRA + PAD_SCANS + FINAL_SCANS]
    catalog.write_text(json.dumps(props, indent=2) + "\n")
