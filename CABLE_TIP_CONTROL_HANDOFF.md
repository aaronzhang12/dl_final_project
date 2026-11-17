# Can a robot choose a better cable swing by watching the cable move?

## Assignment

Build a small simulation study in the existing deep-learning project under `cable_tip_control/`. A gripper holds one end of a hanging cable. Its task is to swing the **free endpoint** into a marked region beyond the gripper’s reach. The robot gets one attempt per target. Test whether video of a separate calibration wiggle improves the motion it selects on an unfamiliar cable. Then test whether the opening of the task motion supplies the same information at lower cost.

Start with the simulator, judge, and no-training pilot. Use the pilot decision below before generating a learning dataset. Reuse working RGB capture, feature caching, and experiment logging where convenient. Keep the cloth, pouring, and parcel experiments intact. All numerical settings below are proposed engineering defaults for this pilot.

## 1. Exactly what counts as a hit

- Use a vertical plane with world coordinates in meters. Define the target as a **virtual disk of radius 0.05 m**. Mark its center in the evaluation overlay. It has no collision geometry. Track a site at the distal end of the last cable segment. The gripper, middle of the cable, and center of the last segment cannot trigger a hit.
- Define task time zero as the start of the common opening. The decision occurs at **0.30 s**. Score the tip over **[0.30 s, 1.30 s]**, inclusive, for every cable, action, and method. The robot commands one forward sweep and then holds the gripper still. The cable can keep moving under its own momentum. A hit counts while rising, falling, or moving sideways, including a natural swing back through the disk before the cutoff. The probe, pre-decision motion, and motion after 1.30 s are outside the scoring window.
- **Primary outcome and training label:** the minimum Euclidean distance in centimeters from the free tip to the **center** of the target during that window. Smaller is better. A near miss and a large miss get different labels. Two successful actions can also differ in accuracy.
- **Secondary outcome:** a hit if that minimum distance is **at most 5 cm**. Report the hit rate. Also report rates at 2.5 and 7.5 cm from the same distances as a sensitivity check. Set all three radii before seeing method performance. Direction, speed, time spent inside, and final resting position carry no reward.
- Use the simulator’s tip position at **every physics step**. Clip each consecutive line segment to the scoring window. Project the target center onto that segment, clamp the projection to the segment ends, and keep the shortest distance. Treat a zero-length segment as a point. This detects a tip that passes completely through the disk between two samples. If logging first entry time, use the segment–circle intersection. Closest approach and first entry can happen at different times.
- Use planar constraints for the primary experiment. If the implementation instead allows out-of-plane motion, explicitly switch to a **3D sphere and 3D world distance** before collecting data. A side-camera overlap alone cannot establish a hit.

**Judge checks before any sweep.** Use synthetic traces with known answers. Check a between-sample crossing with both endpoints outside, a downward crossing after the gripper stops, a stationary point exactly on the boundary, a 5.1 cm near miss, and crossings entirely before and after the window. Check that a segment straddling a time boundary only counts on its eligible portion. Include a scene where the middle of the cable crosses the disk and the free tip misses. Save one replay each of a clear hit and a near miss, with the tip path and the clock overlaid.

## 2. Simulator and control inputs

Start with headless MuJoCo on CPU. A moving gripper and a planar chain of roughly 20 equal rigid links with passive hinge springs and damping are sufficient for the first experiment. Keep the proximal end clamped and the distal end free. Use a timestep around 0.002 s and verify representative trajectories at half that timestep. Check that the tip site is at the physical endpoint. Render only the RGB observations and a small sample of evaluation replays. [MuJoCo modeling documentation](https://mujoco.readthedocs.io/en/stable/modeling.html)

Fix cable length at 0.85 m, with common diameter, segment masses, rest shape, and appearance. Vary **effective bending stiffness and damping** independently. Record the simulator values and units. In an initial smoke test, choose a stable reference pair that produces visible bending and recovery. Try multipliers of 0.5, 1, and 2 on each coefficient for nine development cables. Inspect free decay and the response to the opening. Document the range actually used. These are simulated cable configurations, with no assignment to real material names.

Use a side camera that keeps the whole cable in frame. Capture timestamped RGB at 60 fps as a starting point. Keep rendering independent of stiffness, damping, cable ID, and split. Store world-state traces and an overlay separately. The representation model receives RGB alone. Candidate motion parameters and target coordinates go to the downstream scorer. Probe commands, cable IDs, true coefficients, simulator masks, post-decision frames, and overlays stay out of the encoder.

### One family of executable sweeps

Use one smooth horizontal gripper trajectory per trial. Let positive x point toward the targets and positive z point up. The origin is the starting gripper position. One reproducible starting family is:

```text
s(u) = 10u³ − 15u⁴ + 6u⁵, with u clipped to [0, 1]
x(t) = 0.18 s(t / 0.60) + A s((t − 0.30) / D)     [meters]
z(t) = 0 relative to the initial gripper height
A ∈ {0.12, 0.22, 0.32} meters
D ∈ {0.25, 0.40, 0.55} seconds
```

The first term is common to all nine actions. Until 0.30 s the second term is zero. At 0.30 s the gripper is already moving. The controller can change the remaining travel and its duration without an artificial pause or velocity jump. All nine commands finish by 0.85 s, leaving time to observe the moving tip after the hand stops. Verify that commands up to the decision are identical, that the simulated hand tracks them, and that candidate clips with the same initial state have identical prefixes.

Use three fixed goals for the pilot. Example centers relative to the initial grip are (0.64, −0.70), (0.72, −0.67), and (0.78, −0.60) m. Check that each entire disk is outside the gripper workspace and clear of every opening path. Check broad reachability with the reference cable. If the rig makes a goal geometrically unreachable, adjust it during setup, record why, and freeze it **before** comparing cable-dependent winners. Score all goals from the same tip trace.

### Separate probe

Starting from a settled hang, move the gripper horizontally through 0 → +0.06 → −0.06 → 0 m over three 0.25 s smooth segments. Record the wiggle plus 0.50 s of passive recovery. Use this same script and camera timing on every cable. Start the task from the same settled-state distribution as the other methods. In simulation this can use an independent reset of the same cable. For any time-saving claim, separately measure the physical time to regain the starting pose and include it, alongside probe and inference time. Record whether a single probe is reused across multiple targets.

## 3. Comparisons

| Method | Information allowed | Decision |
|---|---|---|
| Best shared sweep | Target and common starting setup | Choose the action with the smallest average training-cable distance **for this target**. Under meaningful variation in starting pose, also fit a starting-image-and-target baseline. |
| Separate-probe video | Target, starting view, RGB of the independent wiggle | Select the whole swing before task time zero. |
| Opening video | Target, starting view, RGB from this trial through 0.30 s | Select the continuation at 0.30 s. |

Give all methods the same action family, target distribution, and matched task starts. Keep one set of outcome labels for all three. The simulator can branch from a saved decision state to generate training labels. At evaluation each controller commits using only the information in its row and gets credit for its one executed choice. An evaluator may score other candidates offline for diagnostics.

Two inexpensive controls matter. First, provide a single informative frame from the corresponding clip. Use the end of the common opening for the opening model and a predetermined deflected frame for the wiggle model. Second, extract a few measurements from the **same RGB** such as horizontal tip displacement and velocity, midpoint lag, and peak lateral deflection. Fit a small selector with those measurements on source cables. If the opening model wins, compare against tip position and velocity measured at the decision. A gain from knowing the instantaneous swing state is useful feedback. Evidence for a reusable cable representation comes from a probe that helps on an independent task start.

## 4. No-training pilot and decision

1. An existing installation or readily accessible copy of the IRP rope dataset can provide an inexpensive preliminary check. At fixed length and several goals, compare the best shared action against the best per-rope action as density changes. Its published simulation varies length and density. Its original closest-approach measurements do not establish an effect of stiffness, damping, or our scoring window. If only whole-swing trajectory images are available, label that analysis separately. The local pilot can proceed independently. [IRP paper](https://www.roboticsproceedings.org/rss18/p016.pdf) · [Authors’ dataset and code](https://github.com/real-stanford/irp)
2. Run nine development cables × nine actions × three paired task perturbations, **243 task rollouts**. Use small, logged perturbations representative of intended deployment, for example initial cable angle within ±3° and actuator speed calibration within ±2%. Apply the same realization across candidate actions for a given replicate. Simulate command calibration consistently across the opening and follow-through. Generate separate probe clips with independent placement or camera nuisance so filenames, seeds, or matching noise cannot identify the trial.
3. Compare the best shared action per goal against a reference that **knows the cable configuration** and chooses an action per cable and goal. Select both on development replicates, then execute their choices on fresh paired perturbations. Report distance per cable and goal, overall mean and median, hit rates, and action choices. The configuration-aware reference measures how much action choice could matter. It does not establish a learned benefit.
4. Inspect the action-by-cable distance matrices, the number of attainable goals, whether near-best actions differ, and how often the winning strategy reverses under perturbation or the smaller timestep. Compare the effect in centimeters with the 5 cm target radius. A changed action label with essentially identical tip error is weak evidence. Check that RGB from both sensing windows resolves movement by more than the tracker’s repeatability error.
5. **Proceed to training** if attainable goals admit different useful actions across several cables, configuration-aware selection gives a repeatable improvement on fresh perturbations at multiple goals, and the difference matters relative to the target size and numerical variation. As a planning benchmark, an average gain around half a target radius (2.5 cm) would be persuasive. State any different interpretation and show the underlying distances. **Stop and report** if a shared action already solves almost everything, most cables have no feasible candidate, or the apparent advantage comes from one cable/goal or numerical instability. A weak opening signal can justify evaluating the separate probe alone, provided there is action headroom and the wiggle is informative.

## 5. Learning experiment after a successful pilot

- Sample distinct stiffness/damping pairs across the frozen stable range. Reserve entire configurations for validation and test **before fitting anything**. A starting budget is 32 source, 8 validation, and 12 test cables, nine actions, and three paired task starts each, giving 1,404 rollouts and three labels per rollout. Time a small shard first. Keep the nine development configurations separate from the final test. Multiple seeds, targets, and crops of the same cable belong in its split.
- Reuse frozen frame features, e.g. DINOv2-S if already available. Check visually that resizing preserves the thin cable. Cache features once. A small projection and GRU can turn ordered frames into an 8-dimensional vector. Concatenate it with the target coordinates, initial-view features, and candidate (A, D). Train a small MLP to predict continuous closest-center distance with Huber loss. Let the source-task loss update the GRU, projection, and scorer. Physical-parameter labels are unnecessary. Use the same downstream capacity for both video conditions.
- Select checkpoints by **validation error of the actions actually chosen**, in centimeters. On untouched cables, score all nine candidates with the fitted model, execute the one with lowest predicted error, and evaluate its tip trace with the frozen judge. Select the shared baseline on source data. Keep all final comparisons paired by cable, target, and perturbation. Compute uncertainty across held-out cables, retaining their grouped trials. Report uncertainty transparently with a small test set.
- Report first-swing closest-center distance, hit rate, and paired differences for each method. Record preparation, probe, reset/settling, inference, and task duration separately. For the opening method, verify that inference fits the available control latency or evaluate with the measured delay. Report one-off cost and amortized cost over repeated targets on the same cable. Any future target-specific practice is a separate experiment.

## 6. Handoff outputs

Produce a reproducible config and run manifest, a small set of judge checks, raw per-step tip traces, an episode/goal outcome table, action-choice matrices, and a short decision report. Include the physical configuration and seed, target, action, observation source, timestamps, closest distance and time, hit, first entry time if available, and invalid-run reason. Report numerical failures separately and keep them in the episode accounting. Save a few synchronized RGB/overlay replays showing the **same target and cable** under two different actions and the **same target and action** on two different cables. Give the exact command that regenerates the pilot report.

The primary hypothesis is that a separate visual probe improves first-swing motion selection on held-out cables. The opening-video comparison asks whether a robot can gain the same benefit during a movement it already has to make. Prior work has demonstrated a dedicated wiggle for physical identification and zero-shot rope manipulation. Frame the contribution around these comparisons, their costs, and the held-out executed outcomes. [Wiggle and Go!](https://wiggleandgo.github.io/)
