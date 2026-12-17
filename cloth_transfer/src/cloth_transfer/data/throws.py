"""Throw plans, outcome labels and material-level joins; standard library only."""
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

STIFFNESS = ("stretch_stiffness", "bend_stiffness", "shear_stiffness")
PILOT_ACTIONS = {"drop": 0., "slow": 0.4, "fast": 0.8}
# Step 200 is in the common hang, before the first action-dependent command (202).
PRE_THROW = "frames/00200.png"


def read(path):
    return json.loads(Path(path).read_text())


def save_new(path, data):
    path = Path(path)
    encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        f.write(encoded)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def make_plan(pilot):
    if pilot:
        materials = [("firm", [0.8, 1., 0.9], "pilot"),
                     ("bend_soft", [0.8, 0.03, 0.9], "pilot")]
        actions = PILOT_ACTIONS.copy()
        offsets = [0.]
        pairs = 1
    else:
        # Distinct interior points on both axes; exclude the two pilot settings.
        grid = list(itertools.product([.25, .35, .45, .55, .65, .75, .85],
                                      [.045, .075, .12, .20, .32, .52, .85]))
        random.Random(2470).shuffle(grid)
        splits = ["train"] * 24 + ["validation"] * 6 + ["test"] * 8
        materials = [("m%02d" % i, [s, b, .9], split)
                     for i, ((s, b), split) in enumerate(zip(grid, splits))]
        actions = {"drop": 0., "v02": .2, "v04": .4, "v06": .6, "v08": .8}
        offsets = [-.01, 0., .01]
        pairs = 3
    return dict(version=1, mode="pilot" if pilot else "study", actions=actions,
                initial_x_offsets=offsets, source_probe_pairs=pairs,
                materials={name: dict(stiffness=stiff, split=split)
                           for name, stiff, split in materials})


def check_plan(plan):
    import re
    if plan["mode"] not in ("pilot", "study") or plan["version"] != 1:
        raise ValueError("Unknown throw plan.")
    allowed = {"pilot"} if plan["mode"] == "pilot" else {"train", "validation", "test"}
    configs = set()
    for name, spec in plan["materials"].items():
        stiff = tuple(spec["stiffness"])
        if (len(stiff) != 3 or not all(0 < v <= 1 for v in stiff) or stiff in configs
                or spec["split"] not in allowed or not re.fullmatch(r"[a-z][a-z0-9_]*", name)):
            raise ValueError("Invalid or duplicated physical material: " + name)
        configs.add(stiff)
    if set(s["split"] for s in plan["materials"].values()) != allowed:
        raise ValueError("Missing required material split.")
    actions = plan["actions"]
    if (actions.get("drop") != 0 or len(set(actions.values())) != len(actions)
            or len(actions) < 2 or any(not re.fullmatch(r"[a-z][a-z0-9_]*", k) or not 0 <= v <= .9
                                       for k, v in actions.items())):
        raise ValueError("Invalid candidate speeds.")
    offsets = plan["initial_x_offsets"]
    if (not offsets or len(set(offsets)) != len(offsets) or any(not abs(x) <= .03 for x in offsets)
            or not 1 <= plan["source_probe_pairs"] <= 8):
        raise ValueError("Invalid starts or probe allowance.")


def throw_dir(root, plan, material, start, action):
    if plan["mode"] == "pilot" and len(plan["initial_x_offsets"]) == 1:
        return root / material / action
    return root / material / ("start-%02d" % start) / action


def iter_cells(root, plan, splits):
    for mat, spec in plan["materials"].items():
        if spec["split"] in splits:
            for i, dx in enumerate(plan["initial_x_offsets"]):
                for action, speed in plan["actions"].items():
                    yield mat, i, dx, action, speed, throw_dir(root, plan, mat, i, action)


def outcome(folder, plan, mat, action, speed, dx):
    m = read(folder / "manifest.json")
    if m["status"] != "completed":
        raise ValueError("Episode incomplete: %s (%s)" % (folder, m.get("error", m["status"])))
    if (m["material"] != mat or m["action"] != action or m["nominal_speed"] != speed
            or m.get("initial_x_offset", 0.) != dx
            or [m["settings"][k] for k in STIFFNESS] != plan["materials"][mat]["stiffness"]):
        raise ValueError("Throw identity/physics mismatch: %s" % folder)
    offset = m["final_center_x"] - m["target_center_x"]
    metrics = dict(offset=offset, center_error_widths=m["center_error_widths"],
                   particle_error_widths=m["particle_error_widths"],
                   flight_dx=m["forward_travel_to_floor_threshold"])
    if not all(math.isfinite(v) for v in metrics.values()) or type(m["settled"]) is not bool:
        raise ValueError("Invalid measured throw outcome: %s" % folder)
    if (m["target_center_x"], m["release_height"], m["run_up"], m["timestep"]) != (.12, .42, .12, .01):
        raise ValueError("Mixed throw protocol: %s" % folder)
    if not (folder / PRE_THROW).is_file():
        raise ValueError("Missing pre-action image: %s" % folder)
    return dict(metrics, settled=m["settled"], speed=speed, action=action)


def probe_frames(folder, kind, stiffness):
    """Accept only the 32 candidate RGB files from the verified 3.22 s protocol."""
    m = read(folder / "manifest.json")
    if (m.get("valid") is not True or m["status"] != "completed" or m["probe"] != kind
            or m["protocol"]["version"] != "probe-smoke-v2-fixed-targets-rgb-only"
            or m["model_input_policy"] != "ordered_rgb_only_no_commands_or_metadata"
            or [m["settings"][k] for k in STIFFNESS] != stiffness):
        raise ValueError("Probe protocol/physics mismatch: %s" % folder)
    frames = m["frames"]
    names = [f["path"] for f in frames]
    times = [f["time"] for f in frames]
    if (read(folder / "model_frames.json") != {"rgb_frames": names}
            or len(names) != 32 or len(set(names)) != 32 or times != sorted(set(times))
            or times[0] != 0 or not math.isclose(times[-1], 3.22)):
        raise ValueError("Invalid model-frame allowlist/schedule: %s" % folder)
    paths = [(folder / name).resolve() for name in names]
    if any(p.parent != (folder / "frames").resolve() or p.suffix != ".png" or not p.is_file() for p in paths):
        raise ValueError("Missing or unexpected probe image: %s" % folder)
    return paths, (m["commands_sha256"], tuple(times))
