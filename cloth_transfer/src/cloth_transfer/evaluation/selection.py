"""Offline selection on a complete measured candidate grid, not simulator search."""
from collections import defaultdict


def selection_metrics(rows, predictions, shared_action):
    groups = defaultdict(list)
    if len(rows) != len(predictions):
        raise ValueError("Prediction count mismatch")
    for row, prediction in zip(rows, predictions):
        groups[(row["material_id"], row["context_id"])].append((row, float(prediction)))
    report = []
    candidate_set = None
    for (material, context), values in sorted(groups.items()):
        actions = [row["candidate_id"] for row, _ in values]
        if len(set(actions)) != len(actions) or shared_action not in actions:
            raise ValueError("Duplicate/missing candidates")
        if candidate_set is not None and set(actions) != candidate_set:
            raise ValueError("Incomplete candidate grid")
        candidate_set = set(actions)
        chosen = max(values, key=lambda item: (item[1], item[0]["candidate_id"]))[0]
        oracle = max(row["quality"] for row, _ in values)
        shared = next(row["quality"] for row, _ in values if row["candidate_id"] == shared_action)
        report.append({"material_id": material, "context_id": context, "chosen": chosen["candidate_id"],
                       "quality": chosen["quality"], "oracle_quality": oracle,
                       "regret": oracle - chosen["quality"], "shared_quality": shared})
    return {"groups": report, "mean_quality": sum(x["quality"] for x in report)/len(report),
            "mean_regret": sum(x["regret"] for x in report)/len(report),
            "mean_shared_quality": sum(x["shared_quality"] for x in report)/len(report)}
