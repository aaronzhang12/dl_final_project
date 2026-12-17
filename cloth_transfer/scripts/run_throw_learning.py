"""Prepare data, extract features, train or evaluate using the current learning interpreter."""
import argparse
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/"src"))
from cloth_transfer.data.throws import check_plan, make_plan, read, save_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["pilot", "fit", "test"])
    p.add_argument("--throws", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--probes", type=Path)
    p.add_argument("--probe-pair", action="append", default=[])
    p.add_argument("--plan", type=Path, help="Required for study fit/test")
    p.add_argument("--models", type=Path, help="Completed fit output for test evaluation")
    p.add_argument("--reuse-pair", type=Path, help="Validated pilot probe feature index")
    p.add_argument("--backbone", type=Path, default=PROJECT/"external/throw-learning")
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--landing-offset-study", action="store_true",
                   help="Fit speed, image and pooled-video predictors, selecting by validation offset RMSE.")
    args = p.parse_args()
    pilot = args.stage == "pilot"
    test = args.stage == "test"
    if args.landing_offset_study and args.stage != "fit":
        p.error("--landing-offset-study applies to fit. Test uses the saved fit methods.")
    if (not pilot and not args.plan) or (test and not args.models) or args.epochs < 1:
        p.error("Provide a study plan for fit/test, fit output for test and positive epochs.")
    plan = read(args.plan) if args.plan else make_plan(True)
    check_plan(plan)
    if pilot != (plan["mode"] == "pilot"):
        p.error("Plan mode mismatch")
    has_probes = bool(args.probes or args.probe_pair)
    if not pilot and not has_probes:
        p.error("Study comparison requires the matched probe pairs.")
    fit_report = read(args.models/"runs.json") if test else None
    args.output.mkdir(parents=True, exist_ok=False)
    plan_path = args.output/"plan.json"
    save_new(plan_path, plan)
    def run(script, *argv):
        subprocess.run([sys.executable, str(PROJECT/"scripts"/script), *map(str, argv)], check=True)
    raw = args.output/"episodes.json"
    cache = args.output/"features"
    probe_args = ["--probes", args.probes] if args.probes else []
    for pair in args.probe_pair:
        probe_args += ["--probe-pair", pair]
    run("throw_data.py", "prepare", "--plan", plan_path, "--throws", args.throws, "--partition",
        args.stage, "--output", raw, *probe_args)
    run("cache_throw_features.py", "--index", raw, "--output", cache, "--dino-repo", args.backbone/"dinov2",
        "--weights", args.backbone/"dino.pth", "--device", args.device,
        *(["--reuse-pair", args.reuse_pair] if args.reuse_pair else []))
    index = cache/(args.stage+".json")
    results = []
    for seed in ([0] if pilot else [0, 1]):
        methods = ["speed_only", "image_only"]
        if seed:
            methods.remove("speed_only")  # analytic fit is identical across seeds
        if has_probes:
            methods.append("pooled_video")
        encoder = args.output/("encoder-%d" % seed)
        if args.stage == "fit" and not args.landing_offset_study:
            run("train_encoder.py", "--cache-index", cache/"fit-probes.json", "--output", encoder,
                "--seed", seed, "--epochs", min(100,args.epochs), "--device", args.device,
                "--record-collapse")
            if (encoder/"encoder.pt").exists():
                methods.append("probe_gru")
            else:
                results.append(dict(method="probe_gru", seed=seed, status="collapsed_encoder"))
        if test:
            methods = [r["method"] for r in fit_report if r["seed"] == seed and r["status"] == "trained"]
        for method in methods:
            name = "%s-%d" % (method, seed)
            dest = args.output/name
            if test:
                run("train_throw.py", "evaluate", "--checkpoint", args.models/name/"predictor.pt",
                    "--index", index, "--output", dest.with_suffix(".json"), "--device", args.device)
            else:
                options = ["--overfit"] if pilot else []
                if args.landing_offset_study:
                    options += ["--select-by", "offset_rmse"]
                if method == "probe_gru":
                    options += ["--encoder", encoder/"encoder.pt"]
                run("train_throw.py", "fit", "--index", index, "--method", method, "--output", dest,
                    "--seed", seed, "--epochs", args.epochs, "--device", args.device, *options)
            results.append(dict(method=method, seed=seed, status="evaluated" if test else "trained"))
        # Partial progress remains inspectable via individual model directories.
    save_new(args.output/"runs.json", results)
    print("Results:", args.output)


if __name__ == "__main__":
    main()
