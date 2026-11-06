"""Deterministic non-folding commands for the first simulator smoke test."""

import math


def probe_commands(starts, kind, timestep=0.01, motion_seconds=1.0, recovery_seconds=2.0,
                   lift_height=0.15, pull_distance=0.04):
    if kind not in ("lift", "pull"):
        raise ValueError("Probe must be lift or pull.")
    if len(starts) != 2 or any(len(position) != 3 for position in starts):
        raise ValueError("Two 3D picker positions are required.")
    if not all(math.isfinite(value) for position in starts for value in position):
        raise ValueError("Picker positions must be finite.")
    if timestep != 0.01:
        raise ValueError("The pinned simulator uses a fixed 0.01 second timestep.")
    if not 0 < lift_height <= 0.25 or not 0 < pull_distance <= 0.08:
        raise ValueError("Probe displacement exceeds exploratory bounds.")
    for duration in (motion_seconds, recovery_seconds):
        if not math.isfinite(duration) or not 0.5 <= duration <= 5:
            raise ValueError("Probe durations must be within [0.5, 5] seconds.")
        if not math.isclose(round(duration / timestep) * timestep, duration, abs_tol=1e-9):
            raise ValueError("Durations must align with physics steps.")
    targets = [list(position) for position in starts]
    commands = [{"targets": targets, "grip": [True, True], "phase": "grasp"}]
    motion_steps = int(round(motion_seconds / timestep))
    for step in range(1, motion_steps + 1):
        fraction = step / motion_steps
        progress = fraction ** 3 * (10 - 15 * fraction + 6 * fraction ** 2)
        targets = [list(position) for position in starts]
        if kind == "lift":
            for position in targets:
                position[1] += lift_height * progress
        else:
            targets[1][0] += pull_distance * progress
        commands.append({"targets": targets, "grip": [True, True], "phase": kind})
    commands.append({"targets": targets, "grip": [False, False], "phase": "release"})
    release_targets = targets
    for step in range(1, 21):
        targets = [[position[0], position[1] + 0.1 * step / 20, position[2]] for position in release_targets]
        commands.append({"targets": targets, "grip": [False, False], "phase": "retract"})
    for step in range(int(round(recovery_seconds / timestep))):
        commands.append({"targets": targets, "grip": [False, False], "phase": "recovery"})
    return commands


def sampled_steps(total_steps, frame_count=32):
    if total_steps < frame_count - 1 or frame_count < 2:
        raise ValueError("Need enough steps for distinct samples including endpoints.")
    return [round(index * total_steps / (frame_count - 1)) for index in range(frame_count)]


def observation_commands(starts, kind, observation_seconds):
    if observation_seconds not in (1.8, 3.22):
        raise ValueError("Supported versioned windows are 1.8 and 3.22 seconds.")
    return probe_commands(starts, kind)[:int(round(observation_seconds / 0.01))]
