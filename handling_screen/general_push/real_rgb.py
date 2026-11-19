"""Independent real-image test. Each record is one before/after pair and a commanded stroke."""

from io import BytesIO
import json
import tarfile
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull
from measured import BANK, D

COLORS = ["red", "salmon", "ochre", "lemon", "green", "teal", "blue", "tan"]
DIR = np.array([np.cos(np.arange(16) * np.pi / 8), np.sin(np.arange(16) * np.pi / 8)])


def detect(im):
    hsv = np.asarray(im.convert("HSV"))
    h, s, v = hsv.transpose(2, 0, 1)
    masks = [
        ((h > 235) | (h < 4)) & (s > 125),
        ((h < 19) | (h > 249)) & (s > 60) & (s < 145),
        (h >= 18) & (h < 41) & (s >= 145),
        (h > 28) & (h < 55) & (s >= 60) & (s < 145),
        (h >= 52) & (h < 100) & (s > 52),
        (h >= 102) & (h < 139) & (s > 55),
        (h >= 139) & (h < 176) & (s > 62),
        (h >= 12) & (h < 33) & (s > 25) & (s < 62) & (v > 125),
    ]
    out = np.full((8, 17, 2), np.nan)
    for k, mask in enumerate(masks):
        labels, n = ndimage.label(mask)
        if not n:
            continue
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        which = counts.argmax()
        if not 55 <= counts[which] <= 1000:
            continue
        yy, xx = np.where(labels == which)
        pts = np.column_stack([xx, yy])
        out[k, 0] = pts.mean(0)
        out[k, 1:] = pts[(pts @ DIR).argmax(0)]
    return out


def collect():
    path = BANK / "cmu-tracks.npz"
    if path.exists():
        return np.load(path)
    outputs = [{}, {}]
    with tarfile.open(BANK / "cmu.tar.gz", "r|gz") as z:
        for m in z:
            n = m.name
            if n == "data/data.txt":
                lines = z.extractfile(m).read().decode().splitlines()
            if n.endswith(".jpg"):
                im = Image.open(BytesIO(z.extractfile(m).read()))
                outputs[int("end_rgb_data" in n)][int(n[-9:-4])] = detect(im)
    ids = []
    action = []
    initial = []
    final = []
    for line in lines:
        before, after, *nums = line.split()
        i = int(before[-9:-4])
        j = int(after[-9:-4])
        ids.append(i)
        action.append([float(v) for v in nums])
        initial.append(outputs[0][i])
        final.append(outputs[1][j])
    np.savez_compressed(path, ids=ids, action=action, initial=initial, final=final)
    return np.load(path)


def target_row(st, ac):
    orig, stop = ac.reshape(2, 2)
    length = np.linalg.norm(stop - orig)
    if length < 3:
        return
    u = (stop - orig) / length
    axes = np.stack([u, [-u[1], u[0]]], 1)
    local = (st - orig) @ axes
    approach = []
    for item in local:
        if not np.isfinite(item).all():
            approach.append(np.inf)
            continue
        hull = item[1:]
        # Intersect the commanded path with a silhouette expanded by a 4 px fingertip.
        corners = np.concatenate([hull + [0, 4], hull - [0, 4]])
        ring = corners[ConvexHull(corners).vertices]
        end = np.roll(ring, -1, axis=0)
        mask = (ring[:, 1] >= 0) != (end[:, 1] >= 0)
        if not mask.any():
            approach.append(np.inf)
            continue
        a, b = ring[mask], end[mask]
        xs = a[:, 0] - (a[:, 1] / (b[:, 1] - a[:, 1])) * (b[:, 0] - a[:, 0])
        approach.append(
            max(0, xs.min()) if xs.max() > 0 and xs.min() < length else np.inf
        )
    target = int(np.argmin(approach))
    if not np.isfinite(approach[target]):
        return
    obj = local[target]
    center = obj[0]
    hull = obj[1:] - center
    nearest = np.linalg.norm(local[:, 0] - center, axis=1)
    nearest[target] = np.inf
    near = np.nanmin(nearest)
    spread = hull.T @ hull / len(hull)
    x = [
        length,
        *center,
        length - approach[target],
        *hull.min(0),
        *hull.max(0),
        *spread[np.triu_indices(2)],
        min(70, near),
        *u,
    ]
    return target, axes, np.array(x)


def model(source_x, source_y, x):
    # Smooth local linear regression; all bandwidths and normalization come from source.
    mu = source_x.mean(0)
    sd = source_x.std(0).clip(0.3)
    aa = (source_x - mu) / sd
    qq = (x - mu) / sd
    out = []
    for q in qq:
        dist = ((aa - q) ** 2).mean(1)
        ix = np.argpartition(dist, 63)[:64]
        w = np.exp(-dist[ix] / max(0.02, np.median(dist[ix])))
        off = np.column_stack([np.ones(len(ix)), aa[ix] - q])
        reg = np.diag([0.001] + [0.8] * len(q))
        beta = np.linalg.solve(
            off.T @ (w[:, None] * off) + reg, off.T @ (w[:, None] * source_y[ix])
        )
        out.append(beta[0])
    return np.asarray(out)


def run():
    data = collect()
    rows = []
    quality = []
    for i, a, st, en in zip(
        data["ids"], data["action"], data["initial"], data["final"]
    ):
        sel = target_row(st, a)
        if sel is None:
            continue
        k, axes, x = sel
        if not np.isfinite(en[k, 0]).all():
            continue
        shift = en[:, 0] - st[:, 0]
        dist = np.linalg.norm(shift, axis=-1)
        rows.append((i, k, x, shift[k] @ axes))
        quality.append(
            [
                k == np.nanargmax(dist),
                dist[k],
                np.nansum(dist > 4),
                np.isfinite(dist).sum(),
            ]
        )
    ids = np.array([r[0] for r in rows])
    obj = np.array([r[1] for r in rows])
    x = np.stack([r[2] for r in rows])
    y = np.stack([r[3] for r in rows])
    quality = np.array(quality)
    cutoff = 0.70 * (1 + data["ids"].max())
    metrics = {}
    for k in np.unique(obj):
        tr = (ids < cutoff) & (obj != k)
        te = (ids >= cutoff) & (obj == k)
        support = (ids < cutoff) & (obj == k)
        if te.sum() < 8 or support.sum() < 32:
            continue
        base = model(x[tr], y[tr], x[te])

        def score(h):
            return float(np.linalg.norm(h - y[te], axis=1).mean())

        stats = {
            "n": int(te.sum()),
            "no_motion": score(np.zeros_like(base)),
            "population": score(base),
        }
        wrong = (obj == (k + 1) % 8) & (ids < cutoff)
        train = tr & (~wrong)
        base_k = model(x[train], y[train], x[te])
        stats["calibration_base"] = score(base_k)
        for kind, mask in [("correct", support), ("wrong", wrong)]:
            pool = np.flatnonzero(mask)
            # Cross-fit wrong and right residuals so neither control uses its own outcome in prediction.
            supp_pred = model(x[train], y[train], x[pool])
            for count in (2, 8, 32):
                errs = []
                for seed in range(20):
                    pick = np.random.default_rng(351 + seed).choice(
                        len(pool), count, replace=False
                    )
                    b = supp_pred[pick]
                    actual = y[pool[pick]]
                    # Shrink a component-wise slope and bias toward identity/zero.
                    cal = []
                    for j in (0, 1):
                        design = np.column_stack([b[:, j] / 15, np.ones(count)])
                        delta = np.linalg.solve(
                            design.T @ design + np.diag([6, 6]),
                            design.T @ (actual[:, j] - b[:, j]),
                        )
                        cal.append(
                            base_k[:, j] + (base_k[:, j] / 15) * delta[0] + delta[1]
                        )
                    errs.append(score(np.array(cal).T) - score(base_k))
                stats[f"{kind}_{count}_change_px"] = float(np.mean(errs))
        metrics[COLORS[k]] = stats
    report = {
        "n_records": len(data["ids"]),
        "scorable": len(rows),
        "complete_start_end": int((quality[:, 3] == 8).sum()),
        "target_is_largest_mover_for_motion_over4": float(
            np.mean(quality[quality[:, 1] > 4, 0])
        ),
        "per_object": metrics,
        "macro": {
            key: float(np.mean([d[key] for d in metrics.values()]))
            for key in next(iter(metrics.values()))
            if key != "n"
        },
    }
    (D / "real-rgb.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        BANK / "cmu-eval.npz", ids=ids, obj=obj, x=x, y=y, quality=quality
    )


if __name__ == "__main__":
    run()
