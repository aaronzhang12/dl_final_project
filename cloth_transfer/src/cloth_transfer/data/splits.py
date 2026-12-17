"""Draft material-level partitions; freezing requires the folding pilot review."""

import itertools
import math
import random


def coordinates(stiffness):
    stretch, bend, shear = stiffness
    if not (0.1 <= stretch <= 1 and 0.01 <= bend <= 1 and shear == 0.9):
        raise ValueError("Expected stretch/bend ranges and fixed shear 0.9.")
    return ((stretch - 0.1) / 0.9, (math.log10(bend) + 2) / 2)


def distance(first, second):
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(first, second)))


def make_splits(excluded, seed=1430):
    generator = random.Random(seed)
    selected = []
    exclusions = [coordinates(values) for values in excluded if values[2] == 0.9]
    for attempt in range(100000):
        values = [round(generator.uniform(0.1, 1), 6), round(10 ** generator.uniform(-2, 0), 6), 0.9]
        point = coordinates(values)
        if all(distance(point, other) >= 0.085 for other in exclusions + [coordinates(item) for item in selected]):
            selected.append(values)
        if len(selected) == 38:
            break
    if len(selected) != 38:
        raise ValueError("Could not construct separated material configurations.")
    generator.shuffle(selected)
    labels = ["train"] * 24 + ["validation"] * 6 + ["test"] * 8
    manifest = {"schema_version": 1, "dataset_version": "probe-v1-draft", "status": "draft",
                "seed": seed, "parameter_space": "linear_stretch_log10_bend_fixed_shear",
                "minimum_separation": 0.085, "excluded_calibration": excluded,
                "observation_seconds": 1.8, "frames_per_clip": 32,
                "materials": [{"material_id": "material-{:03d}".format(index), "split": split,
                               "stiffness": values, "repeats_per_probe": 1 if split == "test" else 3}
                              for index, (values, split) in enumerate(zip(selected, labels))]}
    validate_splits(manifest)
    manifest["episodes"] = []
    for item in manifest["materials"]:
        for repeat in range(item["repeats_per_probe"]):
            for probe in ("lift", "pull"):
                episode_id = "{}-{}-{}".format(item["material_id"], probe, repeat)
                manifest["episodes"].append({"episode_id": episode_id, "material_id": item["material_id"],
                                             "split": item["split"], "probe": probe, "repeat": repeat,
                                             "directory": "episodes/" + episode_id,
                                             "appearance_seed": generator.randrange(2 ** 32)})
    validate_splits(manifest)
    return manifest


def validate_splits(manifest):
    if manifest.get("schema_version") != 1 or manifest.get("status") not in ("draft", "frozen"):
        raise ValueError("Unsupported dataset schema or status.")
    materials = manifest["materials"]
    if len({item["material_id"] for item in materials}) != len(materials):
        raise ValueError("Duplicate material ID.")
    counts = {split: sum(item["split"] == split for item in materials)
              for split in ("train", "validation", "test")}
    if counts != {"train": 24, "validation": 6, "test": 8} or len(materials) != 38:
        raise ValueError("Expected 24/6/8 material-level split.")
    points = [coordinates(item["stiffness"]) for item in materials]
    if any(distance(first, second) < manifest["minimum_separation"] for first, second in itertools.combinations(points, 2)):
        raise ValueError("Duplicate or insufficiently separated physical configurations.")
    excluded = [coordinates(values) for values in manifest["excluded_calibration"] if values[2] == 0.9]
    if any(distance(point, other) < manifest["minimum_separation"] for point in points for other in excluded):
        raise ValueError("Calibration configuration leaks into main partitions.")
    for item in materials:
        if item["repeats_per_probe"] != (1 if item["split"] == "test" else 3):
            raise ValueError("Unexpected repeat budget.")
    if "episodes" in manifest:
        by_id = {item["material_id"]: item for item in materials}
        expected = {(item["material_id"], probe, repeat) for item in materials
                    for probe in ("lift", "pull") for repeat in range(item["repeats_per_probe"])}
        actual = set()
        identifiers = set()
        for episode in manifest["episodes"]:
            material = by_id[episode["material_id"]]
            combination = (episode["material_id"], episode["probe"], episode["repeat"])
            if episode["split"] != material["split"] or combination in actual or episode["episode_id"] in identifiers:
                raise ValueError("Episode split leakage or duplication.")
            actual.add(combination)
            identifiers.add(episode["episode_id"])
        if actual != expected:
            raise ValueError("Missing or extra planned episodes.")
    return counts
