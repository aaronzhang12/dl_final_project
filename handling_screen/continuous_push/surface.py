"""A smooth source mean and four shared residual functions over continuous goals and actions."""

import json
import numpy as np
from physics import DATA, OLD, OUT, RANGES, REF, SPLITS, loadcfg, metrics, objects


def anorm(a):
    return (np.asarray(a) - RANGES.mean(1)) / (np.ptp(RANGES, axis=1) / 2)


def gnorm(g):
    return (np.asarray(g) - [100, 0, 0]) / [50, 50, 65]


def kernel(x, y, width):
    return np.exp(-0.5 * ((x[:, None] - y[None, :]) ** 2).sum(-1) / width**2)


class Surface:
    def __init__(self):
        d = np.load(OUT / "surface.npz")
        self.goals = d["goals"]
        self.weights = d["weights"]

    def grid(self, g, a):
        kg = kernel(gnorm(g), gnorm(self.goals), 0.80)
        ka = kernel(anorm(a), anorm(REF), 1.00)
        return np.einsum("ga,abf,cb->gcf", kg, self.weights, ka, optimize=True)


def fit():
    goals = np.vstack([loadcfg()["source_goals"], OLD, loadcfg()["intended"]])
    errs = []
    for g in SPLITS["train"]:
        with np.load(DATA / f"train-{g}.npz") as f:
            for obj, rows in zip(objects(g), f["endpoints"]):
                errs.append(metrics(obj, rows[None, :64, :3], goals[:, None])[..., 0])
    y = np.array(errs)
    mean = y.mean(0)
    res = (y - mean).reshape(len(y), -1)
    ev, vec = np.linalg.eigh(res @ res.T)
    dirs = (vec[:, -4:].T @ res).reshape(4, len(goals), 64)
    grid = np.concatenate([mean[..., None], dirs.transpose(1, 2, 0)], axis=-1)
    kg = kernel(gnorm(goals), gnorm(goals), 0.80)
    ka = kernel(anorm(REF), anorm(REF), 1.0)

    def invert(k, reg):
        return np.linalg.solve(k + reg * np.eye(len(k)), np.eye(len(k)))

    w = np.einsum(
        "ia,abf,bj->ijf", invert(kg, 0.014), grid, invert(ka, 0.035), optimize=True
    )
    fitted = np.einsum("ia,abf,bj->ijf", kg, w, ka, optimize=True)
    flat = fitted[:, :, 1:].reshape(-1, 4)
    # Symmetric whitening fixes the scale of the four ridge coefficients.
    eig, v = np.linalg.eigh(flat.T @ flat / len(flat))
    w[:, :, 1:] = w[:, :, 1:] @ ((v / np.sqrt(eig)) @ v.T)
    np.savez_compressed(OUT / "surface.npz", weights=w, goals=goals)
    surf = Surface()
    phi = surf.grid(goals, REF)[:, :, 1:]
    info = np.eye(4)
    seq = []
    for i in range(5):
        benefit = np.einsum("gaf,fh,gah->ga", phi, np.linalg.inv(info), phi)
        for row in seq:
            benefit[:, row["action"]] = -np.inf
            benefit[row["goal_index"]] = -np.inf
        if i == 1:
            benefit[:, REF[:, 0] * REF[seq[0]["action"], 0] > 0] = -np.inf
        t, a = map(int, np.unravel_index(benefit.argmax(), benefit.shape))
        seq.append(dict(goal_index=t, goal=goals[t].tolist(), action=a))
        info += np.outer(phi[t, a], phi[t, a])
    (OUT / "practice.json").write_text(
        json.dumps(
            dict(
                sequence=seq,
                explained=float(ev[-4:].sum() / ev.sum()),
                basis_gram=(
                    phi.reshape(-1, 4).T @ phi.reshape(-1, 4) / phi[:, :, 0].size
                ).tolist(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    fit()
