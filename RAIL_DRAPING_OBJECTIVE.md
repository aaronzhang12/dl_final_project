# Cross-material rail draping from a video demonstration

## Objective

Given a video of a robot draping cloth A over a rail and the bending and stretching properties of cloths A and B, can a model reproduce the demonstrated drape on cloth B on its first attempt?

For example, one demonstration leaves a third of the cloth hanging on the far side of the rail. Another leaves equal lengths on both sides. The video specifies the goal. The two sets of material properties tell the model how the cloth it will handle differs from the one it saw.

## Experiment

Use one rectangular cloth size, one fixed rail, and two grippers in SoftGym. Train on executions from multiple simulated materials. At test time, hold out entire material settings. Give the model a source demonstration and both sets of simulator coefficients. It chooses one draping motion before moving the target cloth. It gets zero target practice attempts or target probe clips.

Compare exact replay of the source gripper commands, a model using the source video alone, and a model using the same video plus both materials' properties. Give the learned methods the same training executions and motion choices.

After release and settling, measure whether the cloth stays on the rail and how closely its far-side overhang matches the source demonstration. Report falls separately so a small overhang error cannot hide a failed hang.

## First pilot

Produce one stable drape on A. Replay its commands on B with only bending stiffness changed. If B misses the demonstrated overhang, try an adjusted release point. Repeat promising comparisons on fresh starts to see whether the improvement exceeds run-to-run variation. This pilot tells us whether material-dependent action choices are worth learning before we select a model.

The [first three simulated drapes](cloth_transfer/experiments/rail-copy-motion/README.md) record the reference, its exact replay, and one manually adjusted release.

The [matched-start check](cloth_transfer/experiments/rail-start-positions/README.md) repeats that comparison nearer to and farther from the rail. The [two-goal experiment](cloth_transfer/experiments/rail-two-goals/README.md) compares a short overhang with a near-even drape. The [first learned policy](cloth_transfer/experiments/rail-video-and-stiffness/README.md) uses those two demonstrations to compare copying, video alone, and video with bending coefficients on held-out target materials.
