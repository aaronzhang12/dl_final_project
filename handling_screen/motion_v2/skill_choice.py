"""Allocate optional finishing strokes; score actual goal-pose success."""

from score import D, torch, nn, np, pixels, Model, losses, json


def main():
    n = 160
    banks = [np.load(D / (key + ".npz")) for key in ("drive", "drive-two")]
    x = pixels(banks[0]["clips"])
    nt = len(x) - n
    success = np.concatenate(
        [losses("laydown", b)[1]["within_pose"][:, :, 0, :] for b in banks], -1
    )
    lengths = [b["out"].shape[2] for b in banks]
    durations = np.r_[np.tile([0.24, 0.60], 9) + 0.65, np.full(12, 1.5)]
    y = torch.FloatTensor(success[:n].mean(1))
    report = {}
    for mode in ("shared", "static", "pooled", "ordered"):
        for seed in (31, 67):
            if mode == "shared":
                prob = y.mean(0).numpy()[None].repeat(nt, 0)
            else:
                torch.manual_seed(seed)
                net = Model(mode, 2, sum(lengths))
                opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
                for _ in range(85):
                    for j in torch.randperm(n).split(32):
                        opt.zero_grad()
                        loss = nn.functional.binary_cross_entropy_with_logits(
                            net(x[j]), y[j]
                        )
                        loss.backward()
                        opt.step()
                with torch.no_grad():
                    prob = net(x[n:]).sigmoid().numpy()
            single = prob[:, : lengths[0]].argmax(1)
            double = lengths[0] + prob[:, lengths[0] :].argmax(1)
            delta = prob[np.arange(nt), double] - prob[np.arange(nt), single]
            vals = {}
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                # A budget is a ceiling. An optional extra stroke is used only for a predicted benefit.
                order = np.argsort(-delta, kind="stable")[: round(frac * nt)]
                use = np.zeros(nt, bool)
                use[order] = delta[order] > 0
                idx = np.where(use, double, single)
                actual = success[n:][np.arange(nt)[:, None], np.arange(2), idx[:, None]]
                vals[str(frac)] = {
                    "success": actual.mean(),
                    "mean_execution_s": durations[idx].mean(),
                    "second_stroke_fraction": use.mean(),
                }
            report[mode + str(seed)] = vals
    (D / "skill-choice.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
