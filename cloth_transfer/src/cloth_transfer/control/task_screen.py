"""Predefined exploratory task families, separate from training and calibration."""

import copy

MATERIALS = {"firm": [0.8, 1.0, 0.9], "bend_soft": [0.8, 0.03, 0.9],
             "stretch_soft": [0.2, 1.0, 0.9], "both_soft": [0.2, 0.03, 0.9]}
TASKS = ("speed_fold", "raised_release", "hanging_laydown", "hanging_fold",
         "disturbed_fold", "spread", "second_fold")


def variants(task):
    base = {"duration": 2.0, "arc": 0.18, "forward": 0.0, "release_height": 0.0,
            "hang_height": 0.35, "disturbance": 0.035, "settle_seconds": 1.5}
    choices = {
        "speed_fold": [("slow", {}), ("medium", {"duration": 1.0}),
                       ("fast", {"duration": 0.7}), ("fast_low", {"duration": 0.7, "arc": 0.08})],
        "raised_release": [("place", {}), ("drop_low", {"release_height": 0.04}),
                           ("drop_high", {"release_height": 0.10}),
                           ("drop_forward", {"release_height": 0.10, "forward": 0.05})],
        "hanging_laydown": [("slow", {"arc": 0.0}), ("fast", {"duration": 0.8, "arc": 0.0}),
                            ("sweep", {"arc": 0.12, "forward": -0.08}),
                            ("high_release", {"arc": 0.0, "release_height": 0.08})],
        "hanging_fold": [("slow", {"arc": 0.0}), ("fast", {"duration": 0.8, "arc": 0.0}),
                         ("sweep", {"arc": 0.12, "forward": 0.08}),
                         ("high_release", {"arc": 0.0, "release_height": 0.08})],
        "disturbed_fold": [("anchor", {}), ("forward", {"forward": 0.05}),
                           ("low", {"arc": 0.08}), ("fast", {"duration": 0.8})],
        "spread": [("table_pull", {"arc": 0.0}), ("lift_pull", {"arc": 0.12}),
                   ("fast_lift", {"arc": 0.12, "duration": 0.8}),
                   ("high_lift", {"arc": 0.24})],
        "second_fold": [("anchor", {}), ("low", {"arc": 0.08}),
                        ("high", {"arc": 0.26}), ("fast", {"duration": 0.8})]}
    if task not in choices:
        raise ValueError("Unknown task")
    return [dict(dict(base, **changes), task=task, variant=name) for name, changes in choices[task]]


def batch_plan(batch):
    if batch == "placement_completion":
        return batch_plan("placement_grid")[34:]
    if batch in ("placement_sweep_smoke", "placement_grid"):
        from cloth_transfer.control.placement import placement_variants
        return [dict(v, material=m, stiffness=stiffness, repeat=r)
                for r in ((0,) if batch == "placement_sweep_smoke" else (0,1))
                for m, stiffness in MATERIALS.items()
                for v in placement_variants()
                if batch == "placement_grid" or (m in ("firm", "both_soft") and v["variant"] in ("sweep_low","sweep_high"))]

    if batch == "placement_height":
        return [dict(v, material=m, stiffness=stiffness, repeat=0,
                     hang_height=.42, top_camera_height=.9, placement_height_smoke=True)
                for m, stiffness in MATERIALS.items()
                for v in variants("hanging_laydown") if v["variant"] in ("slow", "high_release")]

    if batch == "suspended_timing":
        from cloth_transfer.control.layfold import suspended_timing_variants
        return [dict(variant, material=material, stiffness=stiffness, repeat=repeat)
                for repeat in (0, 1) for material, stiffness in MATERIALS.items()
                for variant in suspended_timing_variants()]
    if batch == "suspended_speed":
        from cloth_transfer.control.layfold import suspended_speed_variants
        return [dict(variant, material=material, stiffness=stiffness, repeat=repeat)
                for repeat in (0, 1) for material, stiffness in MATERIALS.items()
                for variant in suspended_speed_variants()]
    if batch == "suspended_fold":
        from cloth_transfer.control.layfold import suspended_fold_variants
        return [dict(variant, material=material, stiffness=stiffness, repeat=repeat)
                for repeat in (0, 1) for material, stiffness in MATERIALS.items()
                for variant in suspended_fold_variants()]
    if batch == "layfold_refine":
        return batch_plan("layfold_refine_0") + batch_plan("layfold_refine_1")
    if batch in ("layfold_refine_0", "layfold_refine_1"):
        from cloth_transfer.control.layfold import layfold_refinement_variants
        return [dict(variant, material=material, stiffness=stiffness, repeat=int(batch[-1]))
                for material, stiffness in MATERIALS.items() for variant in layfold_refinement_variants()]
    if batch == "layfold":
        from cloth_transfer.control.layfold import layfold_variants
        return [dict(variant, material=material, stiffness=stiffness, repeat=0)
                for material, stiffness in MATERIALS.items() for variant in layfold_variants()]
    if batch in ("smoke", "smoke_camera"):
        return [dict(variants(task)[0], material="firm", stiffness=MATERIALS["firm"], repeat=0) for task in TASKS]
    allowed = {"screen_a": (TASKS[:4], 0), "screen_b": (TASKS[4:], 0),
               "repeat_a": (TASKS[:4], 1), "repeat_b": (TASKS[4:], 1)}
    if batch not in allowed:
        raise ValueError("Unknown fixed batch")
    tasks, repeat = allowed[batch]
    return [dict(variant, material=material, stiffness=stiffness, repeat=repeat)
            for task in tasks for material, stiffness in MATERIALS.items() for variant in variants(task)]


def settings_for(base, case):
    settings = copy.deepcopy(base)
    settings.update(zip(("stretch_stiffness", "bend_stiffness", "shear_stiffness"), case["stiffness"]))
    settings.update(seed=case["repeat"], purpose="task_screen_not_train_or_test",
                    camera_position=[0.0, 0.8, 0.65], image_size=480, record_every=5)
    return settings
