"""Geometry diagnostics; never used as learned-model inputs."""

import numpy as np


def footprint(points, spacing=0.003125):
    cells = np.floor(np.round(points[:, [0, 2]] / spacing, 8)).astype(int)
    return {tuple(cell + [delta_x, delta_z]) for cell in cells
            for delta_x in (-1, 0, 1) for delta_z in (-1, 0, 1)}


def measure_task(task, canonical, positions, dimx, dimz):
    if positions.shape != canonical.shape or not np.isfinite(positions).all():
        raise ValueError("Invalid geometry")
    width = float(np.ptp(canonical[:, 0]))
    grid = np.arange(dimx * dimz).reshape(dimz, dimx)
    moving = grid[:, :dimx // 2].flatten()
    stationary = np.flip(grid, axis=1)[:, :dimx // 2].flatten()
    target = canonical.copy()
    flat_task = task in ("spread", "hanging_laydown")
    if not flat_task:
        target[moving] = canonical[stationary]
    if task == "second_fold":
        target[:, 2] = np.abs(target[:, 2])
    pair_error = float(np.linalg.norm(positions[moving] - positions[stationary], axis=1).mean())
    stationary_error = float(np.linalg.norm(positions[stationary] - canonical[stationary], axis=1).mean())
    target_error = float(np.linalg.norm(positions - target, axis=1).mean())
    corners = [0, dimx - 1, dimx * (dimz - 1), dimx * dimz - 1]
    corner_error = float(np.linalg.norm(positions[corners] - target[corners], axis=1).mean())
    actual_cells, target_cells = footprint(positions), footprint(target)
    quality = -target_error / width if flat_task or task == "second_fold" else -(pair_error + 1.2 * stationary_error) / width
    return {"quality": quality, "pair_error": pair_error, "stationary_error": stationary_error,
            "target_error": target_error, "corner_error": corner_error,
            "footprint_iou": len(actual_cells & target_cells) / float(len(actual_cells | target_cells)),
            "target_coverage": len(actual_cells & target_cells) / float(len(target_cells)),
            "height_spread": float(np.ptp(positions[:, 1])), "initial_width": width}
