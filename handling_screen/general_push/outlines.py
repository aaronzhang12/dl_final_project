"""Project low scan triangles and retain disconnected regions, recesses and holes for collision."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import tarfile
import math
import numpy as np
from PIL import Image, ImageDraw
import pymunk as pm
from pymunk import autogeometry
from bench import BANK, D, SHAPES, PROBES, TIP, run, setup, render
from transfer_bank import ACTIONS
from new_shapes import register, NAMES, SCAN_BANK

CAT = D / "contact-outlines.json"


def mesh(name):
    with tarfile.open(SCAN_BANK / (name + ".tgz")) as ar:
        v = []
        f = []
        for line in ar.extractfile(f"{name}/google_16k/textured.obj"):
            if line.startswith(b"v "):
                v.append([float(x) for x in line.split()[1:4]])
            if line.startswith(b"f "):
                f.append([int(x.split(b"/")[0]) - 1 for x in line.split()[1:4]])
    return np.array(v), np.array(f)


def extract(name):
    v, f = mesh(name)
    z = v[:, 2]
    h = (z - z.min()) / np.ptp(z)
    low = v[(h > 0.12) & (h < 0.25), :2]
    center = (low.min(0) + low.max(0)) / 2
    v[:, :2] -= center
    cut = z.min() + 0.25 * np.ptp(z)
    grid = 0.00045
    offset = v[:, :2].min(0) - 0.003
    dims = np.ceil((v[:, :2].max(0) + 0.003 - offset) / grid).astype(int) + 1
    image = Image.new("L", tuple(dims))
    draw = ImageDraw.Draw(image)
    for tri in v[f]:
        if tri[:, 2].min() > cut:
            continue
        poly = []
        for a, b in zip(tri, np.roll(tri, -1, axis=0)):
            if a[2] <= cut:
                poly.append(a[:2])
            if (a[2] <= cut) != (b[2] <= cut):
                poly.append((a + (b - a) * ((cut - a[2]) / (b[2] - a[2])))[:2])
        if len(poly) >= 3:
            draw.polygon(
                [
                    tuple(p)
                    for p in np.rint((np.array(poly) - offset) / grid).astype(int)
                ],
                fill=255,
            )
    mask = np.asarray(image) > 0
    bb = pm.BB(0, 0, int(dims[0] - 1), int(dims[1] - 1))
    lines = autogeometry.march_soft(
        bb, *map(int, dims), 0.5, lambda p: float(mask[round(p[1]), round(p[0])])
    )
    loops = []
    for line in lines:
        if not autogeometry.is_closed(line):
            raise ValueError("unclosed outline")
        ring = np.array(autogeometry.simplify_curves(line, 1.25))[:-1] * grid + offset
        if (
            len(ring) > 2
            and abs(np.cross(ring, np.roll(ring, -1, axis=0)).sum()) / 2 > 3e-6
        ):
            loops.append(ring.round(7).tolist())
    assert loops
    return loops


class Boundary:
    def __init__(self, rings):
        self.rings = [np.asarray(r) for r in rings]
        self.space = pm.Space()
        self.add(self.space, self.space.static_body, np.zeros(2))
        self.segments = list(self.space.shapes)

    def add(self, space, body, com):
        walls = []
        for ring in self.rings:
            r = ring - com
            for k, (a, b) in enumerate(zip(r, np.roll(r, -1, axis=0))):
                seg = pm.Segment(body, a.tolist(), b.tolist(), 0.0003)
                seg.set_neighbors(tuple(r[k - 1]), tuple(r[(k + 2) % len(r)]))
                seg.friction = 0.56
                walls.append(seg)
        space.add(*walls)

    def ray(self, hull, offset, side=0):
        phi = side * math.pi / 2
        tangent = np.array([-math.sin(phi), math.cos(phi)])
        heights = hull @ tangent
        aim = offset * min(heights.max(), -heights.min())

        def query(lane):
            a = pm.Vec2d(-0.5, lane).rotated(phi)
            b = pm.Vec2d(0.5, lane).rotated(phi)
            # Individual capsule queries include fingertip radius even outside the centerline bounding boxes.
            hits = (wall.segment_query(a, b, TIP) for wall in self.segments)
            return min(
                (h for h in hits if h is not None), key=lambda h: h.alpha, default=None
            )

        hit = query(aim)
        if hit is not None:
            return hit, aim, aim
        # A disconnected low-height slice can leave the requested lane entirely empty.
        # Approach the nearest component within its visible lateral span.
        spans = [r @ tangent for r in self.rings]
        lanes = [
            np.clip(
                aim,
                s.min() + min(TIP / 2, np.ptp(s) / 2),
                s.max() - min(TIP / 2, np.ptp(s) / 2),
            )
            for s in spans
        ]
        for lane in sorted(lanes, key=lambda x: abs(x - aim)):
            hit = query(lane)
            if hit is not None:
                return hit, lane, aim
        raise ValueError("no reachable component")

    def hit(self, hull, offset, side=0):
        return self.ray(hull, offset, side)[0]


@lru_cache(maxsize=128)
def boundary(i, j):
    spec = setup(i, j)[0]
    return Boundary([np.asarray(r) * spec[1] for r in catalog()[SHAPES[i]["name"]]])


@lru_cache(maxsize=1)
def catalog():
    return json.loads(CAT.read_text())


def collect(i):
    register()
    file = BANK / f"section-{i:02}.npz"
    if file.exists():
        return
    videos = []
    poses = []
    spans = []
    for j in range(40, 48):
        case = setup(i, j)
        spec = case[0]
        bd = boundary(i, j)
        span = max(0.32, SHAPES[i]["sprite_span_m"] * spec[1] + 0.135)
        seq = []
        for h, cmd in enumerate(PROBES):
            _, frames = run(
                case, cmd, 131402 + 100 * i + 3 * j + h, capture=True, boundary=bd
            )
            seq.append(
                [np.asarray(render(spec, s, size=64, span=span)) for s in frames]
            )
        videos.append(seq)
        spans.append(span)
        poses.append(
            [
                [
                    run(case, cmd, 241331 + 100 * i + 2 * j + r, boundary=bd)[0]
                    for cmd in ACTIONS
                ]
                for r in (0, 1)
            ]
        )
    np.savez_compressed(file, clips=np.uint8(videos), poses=poses, spans=spans)


if __name__ == "__main__":
    CAT.write_text(
        json.dumps({n: extract(n) for n in NAMES}, separators=(",", ":")) + "\n"
    )
    with ProcessPoolExecutor(max_workers=4) as ex:
        list(ex.map(collect, range(19, 27)))
