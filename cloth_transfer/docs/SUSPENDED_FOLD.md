# A simple fixed-pickup folding check

**Aaron approved the single-allocation budget below.**
Completed job9020089:32/32 valid,12m42s. No training.
See [the results and visual-review report](../results/layfold-v3.md).

Task: execute the same pickup, hold the cloth hanging, then lay it down folded.
Every case uses the existing .42 gripper height, two-second pickup and one-second
hold. No learned height choice, extra reset between phases, feedback, or training.

Only the landing waypoint changes in a 2x2 grid:

| Path | Horizontal x | Height y |
| --- | ---: | ---: |
| center_low_fixed | 0 | .12 |
| center_mid_fixed | 0 | .18 |
| retreat_low_fixed | -.04 | .12 |
| outward_mid (existing control) | -.04 | .18 |

All other motion and physics stay fixed: laydown1.5s, folding1.5s, fold arc.08,
release and settling1.5s, cameras, cloth size/mass, timestep and material values.
Both phases are precomputed; motion never branches on measured cloth state.
The setup command is identical, while the hanging shape may depend on material.
The low transition is permitted because it occurs AFTER the common suspended start.

Why this check: retreat_low previously helped firmer cloth, but used a different
starting height. Retest its low transition under the common pickup, with the
current shared winner as a control. This isolates a small, interpretable change.

Existing clear_hang repeat0 records at the .42 start have minimum heights over
ALL particles of .09062 (firm), .08797 (stretch_soft), .07022 (bend_soft) and
.04813 (both_soft). Each exceeds the predeclared near-table cutoff .015. New runs
record this whole-cloth minimum at task start; collection rejects a nonfinite or
<=.015 value as a task-invalid starting condition. This is a geometric clearance
check, not a contact-force sensor or an online controller gate. It verifies the
end of the fixed hold, not uninterrupted clearance throughout the entire lift.

Approved cap: **one20-minute single-GPU allocation,32GiB RAM/four CPUs,
32 episodes** (four calibration materials x four paths x two repeats), no retries.
Use task campaign runner with `--campaign layfold-v3 --batch suspended_fold`. Keep previous campaigns and the shared winner.

Review both repeats, actual laydown/final top-side frames, alignment, displacement,
corner error and footprint together. Require a material-specific improvement over
the best shared path that is larger than repeat variation and visually useful;
a changed argmax alone is not enough. Do not tune a success threshold afterward.
If one shared path still wins, stop this trajectory expansion and discuss changing
the research claim/task. No automatic wider search or neural training follows.
