"""Track the shell from first insert arrival at a rail end to the scoring deadline."""

from upright import D, np, object_at, A, sim
from score import pixels, Model, torch, nn, json


def main():
    n = 160
    bank = np.load(D / "drive.npz")
    x = pixels(bank["clips"])
    out = []
    for j in [*range(n), *range(400, 520)]:
        obj = object_at(j)
        rate = 240 if j < n else 360
        out.append(
            [
                sim(obj, 26201 + 7 * j, "move", a, rate, compliant=True, telemetry=True)
                for a in A
            ]
        )
    raw = np.array(out)
    assert np.allclose(raw[:, :, :2], bank["out"][:, 0], atol=0.0001)
    hit = raw[:, :, 2]
    dx = np.nan_to_num(raw[:, :, 3])
    y = torch.FloatTensor(np.stack([hit, dx / 100], -1))
    res = {}
    for mode in ("static", "pooled", "ordered"):
        for seed in (31, 67):
            torch.manual_seed(seed)
            net = Model(mode, 2, len(A) * 2)
            opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
            for _ in range(85):
                for j in torch.randperm(n).split(32):
                    pred = net(x[j]).reshape(len(j), -1, 2)
                    label = y[j]
                    engaged = label[:, :, 0].bool()
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        pred[:, :, 0], label[:, :, 0]
                    ) + nn.functional.smooth_l1_loss(
                        pred[:, :, 1][engaged], label[:, :, 1][engaged], beta=0.15
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                pred = net(x[n:]).reshape(len(x) - n, -1, 2)
            err = abs(pred[:, :, 1].numpy() * 100 - dx[n:])
            mask = hit[n:].astype(bool)
            res[mode + str(seed)] = {
                "engaged_fraction": hit[n:].mean(),
                "contact_brier": (
                    (pred[:, :, 0].sigmoid().numpy() - hit[n:]) ** 2
                ).mean(),
                "after_contact_dx_mae_mm": err[mask].mean(),
            }
    (D / "after-contact.json").write_text(
        json.dumps(res, indent=2, default=float) + "\n"
    )


if __name__ == "__main__":
    main()
