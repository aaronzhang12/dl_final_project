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
        "offset1": case.get("lay_offset1", [0, 0, 0]),
        "offset2": case.get("lay_offset2", [0, 0, 0]), "timing_bias": 0})
    fold = sample_trajectory(pivot, ends, {"duration": case["fold_duration"],
        "offset1": [0, case["arc"], 0], "offset2": [0, case["arc"], 0], "timing_bias": 0})
    return [("laydown", point) for point in lay[1:]] + [("fold_over", point) for point in fold[1:]]


def layfold_refinement_variants():
    controls = {case["variant"]: case for case in layfold_variants()}
    base = controls["center_high"]
    choices = [("center_high", {}),
               ("retreat_low", {"transition_x": -0.04, "transition_height": 0.12}),
               ("clear_hang", {"hang_height": 0.42}),
               ("outward_high", {"hang_height": 0.42, "transition_x": -0.04}),
               ("farther_out", {"hang_height": 0.42, "transition_x": -0.08}),
               ("outward_mid", {"hang_height": 0.42, "transition_x": -0.04, "transition_height": 0.18}),
               ("outward_slow", {"hang_height": 0.42, "transition_x": -0.04, "lay_duration": 2.5}),
               ("outward_first", {"hang_height": 0.42, "transition_x": -0.04,
                                  "lay_offset1": [-0.08, 0.05, 0.0], "lay_offset2": [-0.04, 0.02, 0.0]})]
    result = []
    for name, changes in choices:
        case = dict(base, **changes)
        case.update(variant=name, duration=case["lay_duration"] + case["fold_duration"], top_camera_height=0.9)
        result.append(case)
    return result


def suspended_fold_variants():
    """A small 2x2 landing-waypoint grid after the identical .42 pickup."""
    base = next(case for case in layfold_refinement_variants() if case["variant"] == "outward_mid")
    return [dict(base, variant=name, transition_x=x, transition_height=y)
            for name, x, y in (("center_low_fixed", 0.0, .12),
                               ("center_mid_fixed", 0.0, .18),
                               ("retreat_low_fixed", -.04, .12),
                               ("outward_mid", -.04, .18))]


def suspended_speed_variants():
    """Same two spatial paths; equal phase durations under each shared deadline."""
    paths = [case for case in suspended_fold_variants()
             if case["variant"] in ("center_low_fixed", "retreat_low_fixed")]
    return [dict(case, variant=case["variant"] + "_t" + str(round(duration * 100)),
                 duration=duration, lay_duration=duration/2, fold_duration=duration/2)
            for duration in (1.2, 2.0, 3.0) for case in paths]


def suspended_timing_variants():
    """Interior durations for the two unchanged low spatial paths."""
    paths = [case for case in suspended_fold_variants()
             if case["variant"] in ("center_low_fixed", "retreat_low_fixed")]
    return [dict(case, variant=case["variant"] + "_t" + str(round(duration * 100)),
                 duration=duration, lay_duration=duration/2, fold_duration=duration/2)
            for duration in (2.2, 2.5, 2.8) for case in paths]
