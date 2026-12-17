from collections import defaultdict
from statistics import mean

from collect import output, plan
from prepare import read, write


def summarize(rows):
    return {"mean_error_pp": mean(r["error_pp"] for r in rows),
            "missed_hangs": sum(not r["on_rail"] for r in rows), "decisions": len(rows)}


def main():
    index = read(output / "cache/rail-index.json")
    train = defaultdict(list)
    validation = {}
    for row in index["records"]:
        release, goal = row["action"]
        if row["split"] == "train":
            train[goal, release].append(row["quality"])
        else:
            validation[row["material_id"], row["context_id"], row["candidate_id"]] = row
    fixed = {g: max(plan["releases"], key=lambda r: mean(train[g, r])) for g in plan["goals"]}
    groups = defaultdict(list)
    for row in validation.values():
        groups[row["material_id"], row["context_id"]].append(row)
    assert len(groups) == 8 and all(len(v) == 6 for v in groups.values())
    shared = [r for r in validation.values() if r["action"][0] == fixed[r["action"][1]]]
    oracle = [max(rows, key=lambda r: r["quality"]) for rows in groups.values()]
    result = {"fixed": summarize(shared), "fixed_release_by_goal": fixed, "best_measured": summarize(oracle),
              "models": [], "paired": [], "gru_gate": []}
    for seed in plan["model_seeds"]:
        directory = output / f"seed-{seed}"
        encoder_history = read(directory / "encoder/history.json")
        result["gru_gate"].append({"seed": seed, "epochs": len(encoder_history),
                                   "max_minimum_std": max(r["minimum_std"] for r in encoder_history),
                                   "eligible": (directory / "encoder/encoder.pt").is_file()})
        selected = {}
        for method_dir in sorted(directory.glob("*/completed.json")):
            method = method_dir.parent.name
            best = min(read(method_dir.parent / "history.json"), key=lambda r: r["validation_mse"])
            rows = [validation[r["material_id"], r["context_id"], r["chosen"]] for r in best["selection"]["groups"]]
            selected[method] = {(r["material_id"], r["context_id"]): r for r in rows}
            result["models"].append(dict(method=method, seed=seed, epoch=best["epoch"], mse=best["validation_mse"],
                                         **summarize(rows), choices=[r["episode_id"] for r in rows]))
        for key, image in selected["image_only"].items():
            video = selected["pooled_video"][key]
            result["paired"].append(dict(seed=seed, material=key[0], context=key[1],
                                         image=image["candidate_id"], video=video["candidate_id"],
                                         image_error_pp=image["error_pp"], video_error_pp=video["error_pp"]))
    write(output / "scores.json", result)
    for row in result["models"]:
        print(row["seed"], row["method"], round(row["mean_error_pp"], 3), row["missed_hangs"], row["decisions"])


if __name__ == "__main__":
    main()
