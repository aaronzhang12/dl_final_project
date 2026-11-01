"""Pure geometry shared by previews and the legacy simulator entry point."""

import math


def timing_fraction(fraction, bias):
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Time fraction must be in [0, 1].")
    if not math.isfinite(bias) or abs(bias) > 4:
        raise ValueError("Demo timing bias must be finite and within [-4, 4].")
    warped = math.exp(bias) * fraction / (1 + math.expm1(bias) * fraction)
    return warped ** 3 * (10 + warped * (-15 + 6 * warped))


def bezier_position(start, end, offset1, offset2, fraction, bias=0.0):
    vectors = (start, end, offset1, offset2)
    if any(len(vector) != 3 or not all(math.isfinite(value) for value in vector) for vector in vectors):
        raise ValueError("Expected finite 3D coordinates.")
    progress = timing_fraction(fraction, bias)
    complement = 1 - progress
    control1 = [start[axis] + (end[axis] - start[axis]) / 3 + offset1[axis] for axis in range(3)]
    control2 = [start[axis] + 2 * (end[axis] - start[axis]) / 3 + offset2[axis] for axis in range(3)]
    return [
        complement ** 3 * start[axis] + 3 * complement ** 2 * progress * control1[axis]
        + 3 * complement * progress ** 2 * control2[axis] + progress ** 3 * end[axis]
        for axis in range(3)
    ]


def sample_trajectory(starts, ends, settings, timestep=0.01):
    duration = settings["duration"]
    if not math.isfinite(duration) or not 0.25 <= duration <= 10:
        raise ValueError("Demo duration must be within [0.25, 10] seconds.")
    if not math.isfinite(timestep) or timestep <= 0:
        raise ValueError("Timestep must be positive and finite.")
    steps = int(round(duration / timestep))
    if steps < 1 or not math.isclose(steps * timestep, duration, abs_tol=1e-9):
        raise ValueError("Duration must be a multiple of the fixed physics timestep.")
    if len(starts) != 2 or len(ends) != 2:
        raise ValueError("Exactly two synchronized picker paths are required.")
    return [
        [bezier_position(start, end, settings["offset1"], settings["offset2"], step / steps,
                         settings["timing_bias"]) for start, end in zip(starts, ends)]
        for step in range(steps + 1)
    ]
