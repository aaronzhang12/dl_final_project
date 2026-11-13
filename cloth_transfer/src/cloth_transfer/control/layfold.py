"""Open-loop, position-continuous laydown and fold-over paths; no cloth feedback."""

from cloth_transfer.control.trajectory import sample_trajectory


def layfold_variants():
    base = {"task": "laydown_fold", "hang_height": 0.35, "release_height": 0.0,
            "settle_seconds": 1.5, "forward": 0.0, "arc": 0.08,
            "transition_x": 0.0, "transition_height": 0.16,
            "lay_duration": 1.5, "fold_duration": 1.5}
    choices = [("center_mid", {}), ("center_low", {"transition_height": 0.10}),
               ("center_high", {"transition_height": 0.22}),
               ("retreat_low", {"transition_x": -0.04, "transition_height": 0.12}),
               ("tall_fold", {"arc": 0.18}),
               ("faster", {"lay_duration": 0.8, "fold_duration": 0.8})]
    result = []
    for name, changes in choices:
        case = dict(base, **changes)
        case.update(variant=name, duration=case["lay_duration"] + case["fold_duration"])
        result.append(case)
    return result


def layfold_path(starts, ends, case):
    pivot = [[case["transition_x"], case["transition_height"], point[2]] for point in starts]
    lay = sample_trajectory(starts, pivot, {"duration": case["lay_duration"],
        "offset1": [0, 0, 0], "offset2": [0, 0, 0], "timing_bias": 0})
    fold = sample_trajectory(pivot, ends, {"duration": case["fold_duration"],
        "offset1": [0, case["arc"], 0], "offset2": [0, case["arc"], 0], "timing_bias": 0})
    return [("laydown", point) for point in lay[1:]] + [("fold_over", point) for point in fold[1:]]
