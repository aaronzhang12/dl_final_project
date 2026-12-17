from cloth_transfer.control.trajectory import sample_trajectory


def hanging_pickup(starts, opposite_edge):
    timestep = 0.01
    lift_seconds = 2.0
    hold_seconds = 1.0
    hang_height = 0.42
    targets = [[edge[0], hang_height, start[2]] for start, edge in zip(starts, opposite_edge)]
    motion = {
        "duration": lift_seconds,
        "offset1": [0, 0, 0],
        "offset2": [0, 0, 0],
        "timing_bias": 0,
    }
    path = sample_trajectory(starts, targets, motion, timestep)
    for positions in path[1:]:
        yield "lift", positions
    for _ in range(round(hold_seconds / timestep)):
        yield "hold", targets
