"""Fit a signed landing-offset regressor or score a locked checkpoint on held-out materials."""
import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np
import torch
from torch import nn
from cloth_transfer.data.features import file_hash
from cloth_transfer.data.throws import check_plan, digest, read, save_new
from cloth_transfer.models.material_encoder import MaterialEncoder
from cloth_transfer.models.quality_predictor import QualityPredictor


def validate(index, actions, allowed):
    plan = index["plan"]
    check_plan(plan)
    if digest(plan) != index["plan_hash"] or set(r["split"] for r in index["rows"]) != allowed:
        raise ValueError("Plan fingerprint or material partitions do not match.")
    observed = set()
    for r in index["rows"]:
        spec = plan["materials"][r["material"]]
        key = (r["material"], r["start"], r["action"])
        if (r["split"] != spec["split"] or actions[r["action"]] != r["speed"] or key in observed
                or not all(math.isfinite(r[k]) for k in ("offset", "center_error_widths"))):
            raise ValueError("Invalid, duplicate or mislabeled throw row.")
        observed.add(key)
    expected = {(mat, i, a) for mat, spec in plan["materials"].items() if spec["split"] in allowed
                for i in range(len(plan["initial_x_offsets"])) for a in actions}
    if expected != observed:
        raise ValueError("Candidate grid is incomplete.")


class Inputs:
    """Load verified features once, keeping metadata separate from neural inputs."""
    def __init__(self, index, cache, method, encoder=None):
        self.rows = index["rows"]
        self.method = method
        tensors = {}
        def load(ref, n):
            path = cache.parent / ref["path"]
            key = (ref["sha256"], n)
            if key not in tensors:
                if path.resolve().parent != cache.parent.resolve() or file_hash(path) != ref["sha256"]:
                    raise ValueError("Missing or corrupt features: " + str(path))
                with np.load(path, allow_pickle=False) as f:
                    array = f["features"]
                if array.shape != (n, 1920) or not np.isfinite(array).all():
                    raise ValueError("Invalid feature array")
                tensors[key] = torch.from_numpy(array).float()
            return tensors[key]

        self.images = [load(r["image"], 1)[0] for r in self.rows]
        self.pairs = defaultdict(list)
        if method == "image_only":
            return
        clips = {}
        for c in index["clips"]:
            mat = c["material_id"]
            if c["split"] != index["plan"]["materials"][mat]["split"]:
                raise ValueError("Probe split mismatch")
            key = (mat, c["repeat"], c["probe"])
            if key in clips:
                raise ValueError("Duplicate probe clip")
            clips[key] = load(c, 32)
        for mat in sorted({r["material"] for r in self.rows}):
            count = index["plan"]["source_probe_pairs"] if index["plan"]["materials"][mat]["split"] == "train" else 1
            for repeat in range(count):
                pair = torch.stack([clips[(mat, repeat, k)] for k in ("lift", "pull")])
                if encoder is not None:
                    with torch.no_grad():
                        pair = encoder(pair).mean(0)
                self.pairs[mat].append(pair)

    def batch(self, ids, checkpoint, device, rng=None):
        image = torch.stack([self.images[i] for i in ids]).to(device)
        speeds = torch.tensor([[self.rows[i]["speed"]] for i in ids], device=device)
        action = (speeds - checkpoint["speed_mean"]) / checkpoint["speed_std"]
        context = {}
        if self.method != "image_only":
            selected = []
            for i in ids:
                pairs = self.pairs[self.rows[i]["material"]]
                selected.append(pairs[rng.integers(len(pairs)) if rng is not None else 0])
            key = "material" if self.method == "probe_gru" else "probes"
            context[key] = torch.stack(selected).to(device)
        return image, action, context


def report(rows, predictions, fixed):
    groups = defaultdict(list)
    details = []
    for r, y in zip(rows, predictions):
        result = {k: r[k] for k in ("material", "start", "action", "speed", "offset", "settled", "center_error_widths")}
        result["predicted_offset"] = float(y)
        groups[(r["material"], r["start"])].append(result)
        details.append(result)
    selections = []
    for (mat, start), candidates in sorted(groups.items()):
        chosen = min(candidates, key=lambda r: (abs(r["predicted_offset"]), r["speed"]))
        ref = next(r for r in candidates if r["action"] == fixed)
        selections.append(dict(material=mat, start=start, selected=chosen["action"],
                               measured_center_error_widths=chosen["center_error_widths"],
                               fixed_error_widths=ref["center_error_widths"],
                               oracle_error_widths=min(r["center_error_widths"] for r in candidates)))
    errors = np.array([r["predicted_offset"] - r["offset"] for r in details])
    return dict(offset_mae=float(np.abs(errors).mean()), offset_rmse=float(np.sqrt((errors**2).mean())),
                selected_center_error_widths=float(np.mean([s["measured_center_error_widths"] for s in selections])),
                fixed_action=fixed, n_unsettled=sum(not r["settled"] for r in rows),
                selections=selections, predictions=details)


def predict(model, inputs, ids, ck, device):
    model.eval()
    with torch.no_grad():
        outputs = []
        for start in range(0, len(ids), 32):
            image, speed, ctx = inputs.batch(ids[start:start+32], ck, device)
            y = model(image, speed, **ctx) * ck["label_std"] + ck["label_mean"]
            outputs.extend(y.cpu().tolist())
        return outputs


def fit(args, data):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    pilot = data["partition"] == "pilot"
    if pilot != args.overfit or data["partition"] not in ("pilot", "fit"):
        raise ValueError("Use --overfit only on pilot data. Fit accepts no test partition.")
    validate(data, data["plan"]["actions"], {"pilot"} if pilot else {"train", "validation"})
    rows = data["rows"]
    train_ids = [i for i, r in enumerate(rows) if r["split"] in ("train", "pilot")]
    score_ids = train_ids if pilot else [i for i, r in enumerate(rows) if r["split"] == "validation"]
    source = [rows[i] for i in train_ids]
    score_rows = [rows[i] for i in score_ids]
    def avg(key, action):
        return float(np.mean([r[key] for r in source if r["action"] == action]))
    actions = data["plan"]["actions"]
    fixed = min(actions, key=lambda a: (avg("center_error_widths", a), actions[a]))
    ck = dict(schema=1, method=args.method, seed=args.seed, pilot=pilot, fixed=fixed,
              means={a: avg("offset", a) for a in actions}, plan_hash=data["plan_hash"],
              representation=data.get("representation"), probe_protocol=data.get("probe_protocol"),
              fit_index_sha256=file_hash(args.index))
    args.output.mkdir(parents=True, exist_ok=False)
    encoder = None
    if args.method == "speed_only":
        metrics = report(score_rows, [ck["means"][r["action"]] for r in score_rows], fixed)
    else:
        if args.method == "probe_gru":
            if not args.encoder:
                raise ValueError("Provide a trained Stage A --encoder.")
            saved = torch.load(args.encoder, map_location="cpu", weights_only=True)
            if digest(saved["cache_provenance"]) != data["probe_index_sha256"]:
                raise ValueError("Encoder was trained on different probes/features.")
            encoder = MaterialEncoder().eval().requires_grad_(False)
            encoder.load_state_dict(saved["model"])
            ck["encoder"] = encoder.state_dict()
            ck["encoder_sha256"] = file_hash(args.encoder)
        inputs = Inputs(data, args.index, args.method, encoder)
        model = QualityPredictor(1, args.method).to(args.device)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        for field, name in [("speed", "speed"), ("offset", "label")]:
            arr = [r[field] for r in source]
            ck[name+"_mean"] = float(np.mean(arr))
            ck[name+"_std"] = max(float(np.std(arr)), 1e-6)
        best = (float("inf"), float("inf"))
        history = []
        ck["select_by"] = args.select_by
        for epoch in range(args.epochs):
            ids = rng.permutation(train_ids)
            model.train()
            for start in range(0, len(ids), 32):
                batch = ids[start:start+32]
                image, speed, ctx = inputs.batch(batch, ck, args.device, rng)
                y = torch.tensor([rows[i]["offset"] for i in batch], dtype=torch.float32, device=args.device)
                loss = nn.functional.mse_loss(model(image, speed, **ctx), (y-ck["label_mean"])/ck["label_std"])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                opt.zero_grad()
                loss.backward()
                opt.step()
            metrics = report(score_rows, predict(model, inputs, score_ids, ck, args.device), fixed)
            selection_error = metrics["selected_center_error_widths"]
            rmse = metrics["offset_rmse"]
            rank = (rmse, selection_error) if args.select_by == "offset_rmse" else (selection_error, rmse)
            history.append(dict(epoch=epoch+1, selection_error=selection_error, rmse=rmse))
            if rank < best:
                best = rank
                ck.update(epoch=epoch+1, weights={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            if not pilot and epoch+1 - ck["epoch"] >= args.patience:
                break
        model.load_state_dict(ck["weights"])
        metrics = report(score_rows, predict(model, inputs, score_ids, ck, args.device), fixed)
        save_new(args.output/"history.json", history)
    torch.save(ck, args.output/"predictor.pt")
    save_new(args.output/"metrics.json", dict(metrics, split="pilot_in_sample" if pilot else "validation"))
    print(args.method, "pilot_in_sample" if pilot else "validation", "offset RMSE:", metrics["offset_rmse"])


def evaluate(args, data):
    if data["partition"] != "test":
        raise ValueError("Final evaluation requires a held-out index.")
    validate(data, data["plan"]["actions"], {"test"})
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ck["pilot"] or ck["plan_hash"] != data["plan_hash"]:
        raise ValueError("Pilot checkpoint or mismatched study plan.")
    if ck["method"] == "speed_only":
        estimates = [ck["means"][r["action"]] for r in data["rows"]]
    else:
        if ck["representation"] != data["representation"]:
            raise ValueError("DINOv2 weights/preprocessing mismatch.")
        if ck["method"] != "image_only" and ck["probe_protocol"] != data["probe_protocol"]:
            raise ValueError("Probe command hashes or frame schedule differ.")
        encoder = None
        if ck["method"] == "probe_gru":
            encoder = MaterialEncoder().eval().requires_grad_(False)
            encoder.load_state_dict(ck["encoder"])
        inputs = Inputs(data, args.index, ck["method"], encoder)
        model = QualityPredictor(1, ck["method"]).to(args.device)
        model.load_state_dict(ck["weights"])
        estimates = predict(model, inputs, list(range(len(data["rows"]))), ck, args.device)
    result = report(data["rows"], estimates, ck["fixed"])
    save_new(args.output, dict(result, split="test", seed=ck["seed"], method=ck["method"],
                               checkpoint_sha256=file_hash(args.checkpoint), test_index_sha256=file_hash(args.index)))
    print(ck["method"], "test offset RMSE:", result["offset_rmse"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit")
    test = sub.add_parser("evaluate")
    for cmd in (train, test):
        cmd.add_argument("--index", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--device", default="cpu")
    train.add_argument("--method", choices=["speed_only", "image_only", "pooled_video", "probe_gru"], required=True)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--overfit", action="store_true")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--patience", type=int, default=15)
    train.add_argument("--select-by", choices=["selected_center_error_widths", "offset_rmse"],
                       default="selected_center_error_widths")
    train.add_argument("--encoder", type=Path)
    test.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()
    if args.command == "fit" and (args.epochs < 1 or args.patience < 1):
        p.error("Epochs and patience must be positive.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    (fit if args.command == "fit" else evaluate)(args, read(args.index))


if __name__ == "__main__":
    main()
