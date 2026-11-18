"""Predict the expected observed goal error per candidate; compare to scoring a mean pose."""

from mixed import menu
from unseen import D, GOALS, Forward, torch, nn, pixels, actions, np, json


def action_tensor(fresh):
    rows = menu(fresh)
    return torch.cat(
        [
            actions([row[1:] for row in rows]),
            torch.FloatTensor([row[0] == "coast" for row in rows])[:, None],
        ],
        1,
    )


def ground(pose, obj, g):
    # pose in simulator metres, goal in metres/radians; return loss in decimetres.
    sym = torch.where(obj[:, 0] == 0, 2.0, 1.0)[:, None, None]
    d = pose[:, :, :, 2] - g[:, None, None, 2]
    d = torch.atan2(torch.sin(sym * d), torch.cos(sym * d)) / sym
    oriented = ((obj[:, 0] == 0) | (obj[:, 0] == 3) | (obj[:, 0] == 4))[:, None, None]
    arm = 2 * obj[:, 1, None, None] * oriented
    xy = torch.linalg.vector_norm(pose[:, :, :, :2] - g[:, None, None, :2], dim=-1)
    return torch.hypot(xy, arm * torch.sin(d / 2)) * 10, xy


def input_terms(z, act, g, objs):
    n = len(z)
    k = len(act)
    orient = ((objs[:, 0] == 0) | (objs[:, 0] == 3) | (objs[:, 0] == 4)).float()
    info = torch.stack(
        [
            10 * g[:, 0],
            10 * g[:, 1],
            g[:, 2],
            orient,
            (objs[:, 0] == 0).float(),
            20 * objs[:, 1],
        ],
        -1,
    )
    return torch.cat(
        [
            z[:, None].expand(-1, k, -1),
            act[None].expand(n, -1, -1),
            info[:, None].expand(-1, k, -1),
        ],
        -1,
    )


def estimate(net, x, act, objs, goals):
    z = net.encode(x)
    return torch.stack(
        [net.head(input_terms(z, act, g, objs)).squeeze(-1) for g in goals], 1
    )


def metrics(picks, cost, xy, valid):
    p = picks[:, None, :, None].expand(-1, 2, -1, -1)
    vals = cost.gather(-1, p).squeeze(-1).numpy() * 100
    return {
        "pose_mm": float(vals.mean()),
        "position_mm": float(xy.gather(-1, p).mean() * 1000),
        "success": float(valid.float().gather(-1, p).mean()),
        "release_fraction": float((picks >= 12).float().mean()),
    }, vals


def main():
    src = np.load(D / "mixed.npz")
    ev = np.load(D / "mixed-confirm.npz")
    x = pixels(src["clips"])
    xe = pixels(ev["clips"])
    obj = torch.FloatTensor(src["objects"])
    oe = torch.FloatTensor(ev["objects"])
    ps = torch.FloatTensor(src["poses"])
    pe = torch.FloatTensor(ev["poses"])
    act = action_tensor(False)
    qa = action_tensor(True)
    goals = [
        torch.FloatTensor([x / 1000, y / 1000, theta])[None].repeat(len(xe), 1)
        for x, y, theta in GOALS
    ]
    cost = torch.stack([ground(pe, oe, g)[0] for g in goals], 2)
    xy = torch.stack([ground(pe, oe, g)[1] for g in goals], 2)
    f = oe[:, 0, None, None, None]
    factor = torch.where(f == 0, 2.0, 1.0)
    angle = pe[:, :, None, :, 2] - torch.stack(goals, 1)[:, None, :, None, 2]
    da = (
        torch.atan2(torch.sin(factor * angle), torch.cos(factor * angle)).abs() / factor
    )
    valid = (xy <= 0.020) & ((da <= np.deg2rad(20)) | (f == 1) | (f == 2))
    results = {}
    rows = {}
    for mode in ("shared", "static", "pooled", "ordered"):
        for seed in (31, 67):
            torch.manual_seed(seed)
            net = Forward(mode, 4)
            net.head = nn.Sequential(
                nn.Linear(18, 96),
                nn.GELU(),
                nn.Linear(96, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.001)
            for _ in range(160):
                for j in torch.randperm(len(x)).split(32):
                    # Goals cover a fixed task workspace. The four evaluation goals are never needed in training.
                    g = torch.rand(len(j), 3) * torch.FloatTensor(
                        [0.075, 0.060, 1.40]
                    ) + torch.FloatTensor([0.070, -0.030, -0.70])
                    true = ground(ps[j], obj[j], g)[0].mean(1)
                    predicted = estimate(net, x[j], act, obj[j], [g])[:, 0]
                    opt.zero_grad()
                    loss = nn.functional.smooth_l1_loss(predicted, true, beta=0.20)
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                est = estimate(net, xe, qa, oe, goals)
            for name, sl in [
                ("both", slice(None)),
                ("direct", slice(0, 12)),
                ("release", slice(12, None)),
            ]:
                pick = est[:, :, sl].argmin(-1) + (sl.start or 0)
                key = f"{mode}{seed}_{name}"
                results[key], rows[key] = metrics(pick, cost, xy, valid)
    # Previously trained forward model. This comparison uses the same new objects, actions and goals.
    net = Forward("ordered", 4)
    net.load_state_dict(torch.load(D / "mixed-push-forward.pt", weights_only=True))
    with torch.no_grad():
        pred = net(xe, qa)
    fac = torch.where(oe[:, 0] == 0, 2.0, 1.0)[:, None]
    predpose = torch.cat(
        [
            pred[:, :, :2] / 10,
            (torch.atan2(pred[:, :, 3], pred[:, :, 2]) / fac)[:, :, None],
        ],
        -1,
    )
    forward_cost = torch.stack(
        [ground(predpose[:, None], oe, g)[0][:, 0] for g in goals], 1
    )
    for name, sl in [("both", slice(None)), ("direct", slice(0, 12))]:
        pick = forward_cost[:, :, sl].argmin(-1) + (sl.start or 0)
        key = "forward31_" + name
        results[key], rows[key] = metrics(pick, cost, xy, valid)
    for name, v in rows.items():
        grouped = (rows["static31_both"] - v).reshape(-1, 4, 2, 4).mean((1, 2, 3))
        results[name]["gain_ci_vs_static31"] = np.percentile(
            np.random.default_rng(53).choice(grouped, (5000, len(grouped))).mean(1),
            [2.5, 97.5],
        ).tolist()
    (D / "goal-score.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
