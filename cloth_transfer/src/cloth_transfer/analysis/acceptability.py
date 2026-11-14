"""Post-hoc geometric acceptance diagnostics, not model inputs or validated tolerances."""
import numpy as np


def fold_diagnostics(canonical, final, dimx=48, dimz=32):
    canonical, final = np.asarray(canonical), np.asarray(final)
    if canonical.shape != (dimx*dimz, 3) or final.shape != canonical.shape or dimx % 2:
        raise ValueError('Expected an even-width XYZ cloth grid')
    if not np.isfinite(canonical).all() or not np.isfinite(final).all():
        raise ValueError('Nonfinite geometry')
    width = float(np.ptp(canonical[:, 0]))
    if width <= 0:
        raise ValueError('Degenerate cloth width')
    grid = np.arange(dimx*dimz).reshape(dimz, dimx)
    moving = grid[:, :dimx//2]
    stationary = np.flip(grid, axis=1)[:, :dimx//2]
    target = canonical.copy()
    target[moving.ravel()] = canonical[stationary.ravel()]
    pair = np.linalg.norm(final[moving.ravel()]-final[stationary.ravel()], axis=1)
    # Three open boundaries of the moving half, paired by material correspondence.
    # Exclude the internal fold boundary, whose separation includes bend radius.
    boundary = np.zeros(moving.shape, dtype=bool)
    boundary[:, 0] = True
    boundary[0, :] = True
    boundary[-1, :] = True
    edge = np.linalg.norm(final[moving[boundary]]-final[stationary[boundary]], axis=1)
    corners = [0, dimx-1, dimx*(dimz-1), dimx*dimz-1]
    corner = np.linalg.norm(final[corners]-target[corners], axis=1)
    drift = np.linalg.norm(final[stationary.ravel()]-canonical[stationary.ravel()], axis=1)
    # Robust vertical extent is a proxy for curl/raised fabric, not a wrinkle detector.
    height = final[:, 1]
    return dict(pair_mean=float(pair.mean()/width), pair_p95=float(np.percentile(pair,95)/width),
                edge_mean=float(edge.mean()/width), edge_p95=float(np.percentile(edge,95)/width),
                edge_max=float(edge.max()/width), corner_max=float(corner.max()/width),
                stationary_mean=float(drift.mean()/width), stationary_p95=float(np.percentile(drift,95)/width),
                raised_extent=float((np.percentile(height,95)-np.percentile(height,5))/width),
                height_max_extent=float(np.ptp(height)/width), width=width)


LIMITS = dict(pair_mean=(.05,.08,.12), edge_p95=(.08,.12,.18),
              stationary_mean=(.04,.07,.10), corner_max=(.08,.12,.18),
              raised_extent=(.03,.05,.08), footprint_iou=(.90,.85,.80))


def failures(metrics, limits):
    return [key for key,value in limits.items()
            if (metrics[key] < value if key == 'footprint_iou' else metrics[key] > value)]


def transfer(rows, limits, choose):
    """Select using one repeat only. Abstention is not a successful fast fold."""
    materials = sorted({r['material'] for r in rows})
    durations = sorted({r['duration'] for r in rows})
    cells = {(r['material'],r['duration'],r['repeat']):r for r in rows}
    if len(cells) != len(rows) or set(cells) != {(m,d,r) for m in materials for d in durations for r in (0,1)}:
        raise ValueError('Incomplete or duplicate grid')
    passed = lambda m,d,r: not failures(cells[m,d,r]['metrics'], limits)
    # Maximize calibration pass coverage, then minimize time. Do not silently
    # pretend the shared choice passes all materials if no shared candidate does.
    shared = min(durations,key=lambda d:(-sum(passed(m,d,choose) for m in materials),d))
    picks = {m:next((d for d in durations if passed(m,d,choose)),None) for m in materials}
    evaluation = 1-choose
    good = [m for m in materials if picks[m] is not None and passed(m,picks[m],evaluation)]
    shared_good = [m for m in materials if passed(m,shared,evaluation)]
    attempted = [picks[m] for m in materials if picks[m] is not None]
    return dict(selection_repeat=choose, shared_duration=shared,
                shared_pass_count=len(shared_good), shared_pass_materials=shared_good,
                selected=picks, selected_pass_count=len(good), selected_pass_materials=good,
                attempted=len(attempted), abstentions=len(materials)-len(attempted),
                mean_attempted_duration=sum(attempted)/len(attempted) if attempted else None,
                all_material_saving=shared-sum(attempted)/len(materials)
                if len(good)==len(materials) and len(shared_good)==len(materials) else None)
