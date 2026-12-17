
# Parcel handoff pilot: can visual probes improve a one-shot launch?

## Assignment

Implement and evaluate a bounded, no-neural-training pilot in PyBullet. A launcher transfers an unknown parcel across a gap into a fixed receiving tray. It chooses one launch speed and angle before release. The parcel is unactuated after release. A camera may observe the result, but there is no second push or mid-flight correction.

Answer two separate questions:

1. **Is there a useful decision to make?** Can parcel-specific launches achieve reliably better **retention** than the best shared speed and angle?
2. **Is there a reason to learn a representation?** Can simple measurements from standardized slide and drop videos already recover that advantage? If they cannot, is there a repeatable, visible cue they miss?

The pilot studies effective **parcel–liner contact behavior**, not material names, intrinsic elastic moduli, true box deformation, or general object recognition. Preserve previous projects and results. Use a self-contained `parcel_handoff/` directory in the implementation repository, following its existing conventions where practical. Reuse recording, reporting, and campaign infrastructure if helpful; do not depend on SoftGym. Keep dry-run/smoke execution distinct from the scored campaign. Do not start neural training or expand the campaign automatically.

## 1. Simulation and reference scene

- Use Python and [PyBullet](https://github.com/bulletphysics/bullet3) in `DIRECT` mode with explicit `stepSimulation` calls. Start with the headless software renderer for RGB; use GUI only for local inspection. Pin the working package version and save resolved scene and solver settings with every run. Start CPU-only and profile the smoke test before scheduling cluster jobs. No robot-arm model, RL, fluid, or deformable solver in this pilot.
- Use meters, seconds, and kilograms. Let +x be the launch direction, +z up, and y lateral. Gravity is 9.81 m/s² downward. Start with a 1/240 s fixed physics step and about 50 solver iterations; log the actual settings. Avoid real-time stepping. Check a representative success, a hard bounce, and a near-threshold case at 1/480 s at the same physical duration. Flag material changes in the conclusion; do not silently tune the solver to favor a result.
- Starting parcel: a rigid box **0.18 m × 0.12 m × 0.06 m**, **0.35 kg**, centered center of mass. Fix inertia, appearance, shape, linear/angular damping, and rolling/spinning friction across settings. Zero the nominal release spin. The launch direction changes across actions; nominal box pitch, roll, and yaw do not.
- Starting geometry: release the box center at **(0, 0, 0.30) m**. The receiving floor top is at z = 0; the tray interior spans **x = 0.55 to 0.95 m**, **y = −0.15 to +0.15 m**. Start with a **0.04 m rim height** above the floor. Build the floor and walls as static collision bodies or individually trackable links. Use a separate catch floor below the tray to identify misses. Verify there is no accidental support or collision on the free-flight path. These dimensions are smoke-test defaults, not evidence of a real packaging specification. Adjust once for physical feasibility if necessary and freeze before screening; do not shrink the tray after seeing a strong shared result.
- Model the launcher by setting initial box pose and velocity exactly once per trial. Use `resetBasePositionAndOrientation`/`resetBaseVelocity` or an equivalent fresh spawn, not per-step velocity overrides. Log actual release state and the implied speed and velocity angle. This isolates post-release dynamics; it does not validate a real launch mechanism or gripper.
- Use one fixed tray lining. Define and log wall contact parameters too. Apply contact settings consistently across the tray and the probe coupon, with any intentionally different rim contacts documented. A passive guide or more forgiving tray may be a better engineering solution; if an obvious feasible change would solve the task, scope any claim to the fixed hardware rather than implying the adaptive launcher is necessary.

## 2. Nine contact settings, verified from their behavior

Cross **three friction levels × three rebound levels** independently. As smoke-test starting values, try parcel `lateralFriction` **0.15 / 0.40 / 0.75** and parcel `restitution` **0.10 / 0.40 / 0.75**. Hold both liner settings fixed. The numbers configure Bullet; they are not measurements of the effective contact pair. PyBullet’s [restitution example](https://github.com/bulletphysics/bullet3/blob/master/examples/pybullet/examples/restitution.py) also shows a low-speed restitution threshold. Check that threshold and both partners’ contact settings before interpreting an absence of rebound. Record the engine parameters and settings on both sides of every contact.

Run a few standardized slides and drops first. Confirm that low/middle/high levels produce stable, distinguishable skid and rebound behavior and that resting RGB has no setting-dependent color, marker, texture, or geometry. Use trajectory traces to troubleshoot contact settings and RGB to check the cue is observable. If levels are indistinguishable or unstable, revise the settings once in smoke testing. Pick the middle level for its observed response, not because the simulator parameter must be evenly spaced. Freeze the nine settings before scoring the launch grid. They are calibration settings, not a final generalization test.

## 3. Two fixed, non-launch RGB probes

Make a flat, level probe coupon with the same lining as the tray floor and enough clear area that the parcel cannot hit a lip during either measurement. Reset between the probes and each launch. This tests information from a separate interaction; it does not demonstrate a physical workcell can probe without repositioning.

1. **Slide:** Put the box level on the lining at a fixed location, launch it horizontally at **0.6 m/s** with zero spin, and film until it stops or for **2 s**, whichever comes first. Make the coupon long enough for the lowest friction setting. Inspect the trace for corner impacts, tipping, or wall contact. The actual initial velocity must agree across settings. A later real implementation could use a calibrated launcher, but do not add a pusher whose material-dependent push would confound this pilot.
2. **Drop:** Release the level box from rest with its bottom **0.08 m** above the same lining. Record the fall, first impact, and rebound, up to **1.2 s** to start. Check that the camera captures the first apex and distinguishes no rebound from missed frames. A gentle normal drop need not characterize a faster oblique impact. Record impact velocity in launch diagnostics to assess that mismatch.

Use fixed lighting, camera geometry, framing, and timing per probe type. Start at **320×240 or 480×320** with timestamps, roughly **60 fps for slides** and **120 fps for drops** if render cost permits. At 240 simulation steps/s those are one frame every 4 and 2 steps, respectively. For slow/zero bounce, record a censored or unresolved estimate rather than inventing one. Render clean RGB without annotations; use separate debug views for masks and overlays. Verify that the frame at time zero is freshly rendered after reset. Keep full timestamps if subsampling later.

Collect at least one probe pair per setting, with a second independently perturbed or separately initialized pair if inexpensive. If resets are identical, repeated clips are reproducibility checks, not independent examples. Keep command logs, timestamps, and simulator states separate from the encoder. The eventual encoder gets RGB only; candidate task actions can enter the downstream scorer.

### Measured-feature baseline from the same RGB

Implement an RGB tracker before any neural encoder. Use a fixed orthographic view with a known world scale and a simple foreground mask or identical markers on every box. Recover horizontal position from the slide and vertical position from the drop. If the parcel rotates, use a suitable centroid or multiple markers and flag unreliable estimates. Calibrate against known dimensions, and audit tracking against simulator traces on development episodes; the **RGB baseline itself cannot read simulator state** or segmentation IDs.

- Fit horizontal position versus time over the clean slide interval before stopping. Use the fitted deceleration, in m/s², as the skid feature. Record the fit window and quality. Stop distance is a useful cross-check; don't use a second measurement if the track is clipped by the image boundary.
- Find the first rebound apex relative to the box’s center height at contact. Use the rebound height as the second feature. If orientation at contact and apex is comparable, an optional effective restitution estimate is `sqrt(rebound_height / drop_height)`, with both heights measured relative to the same contact reference. Track rotation and unresolved bounce separately as diagnostics. Do not claim exact recovery of Bullet’s configured coefficients.

Both the simple feature baseline and any eventual learned encoder get the **same RGB clips**. A resting still is a sanity check for data leakage, not the main competition. An informative in-probe frame or a short frame stack from each clip and pooled frame features are stronger controls for whether temporal order adds anything.

## 4. Launch screening matrix

Use **3 angles × 5 speeds per angle × 9 contact settings = 135 nominal screening launches**. Start with launch velocity angles of **0°, 10°, and 20° upward** in the x–z plane, holding nominal orientation and spin fixed. A smoke check should verify that the angles are sensible for one launcher and that the parcel can enter the tray without an impossible rim collision.

Choose five speeds per angle using free-flight estimates as a starting point. For the starting geometry, aim for nominal floor-crossing x positions **0.47, 0.63, 0.75, 0.87, 1.03 m**. Compute initial speed from the first descending crossing where the level box’s bottom would meet the floor, ignoring rims for this calculation. For horizontal displacement `dx`, positive bottom-to-floor clearance `h`, and launch angle `theta`:

```text
t = sqrt(2 * (h + dx * tan(theta)) / g)
speed = dx / (cos(theta) * t)
velocity = (speed * cos(theta), 0, speed * sin(theta))
```

This only brackets actions; score actual simulated collisions, not the ballistic estimate. Verify speed and angle bounds, then freeze all 15 candidate actions. **Every contact setting gets the same list**, even if different angles use different absolute speeds. Do not tailor candidate spacing per material. Label candidates by actual angle/speed, not just target aim point.

Before running, specify small plausible release perturbations for confirmation. Starting engineering values: lateral/vertical position perturbations up to **5 mm**, yaw up to **2°**, and speed up to **2%** while keeping positive speeds. Treat these as simulated tolerances, not measured hardware noise. Save an explicit perturbation table. Apply the same perturbation to each compared strategy for a given setting and repeat. Keep commanded action separate from the realized perturbed release state; the selector does not get to know a future actuation error. Do not count deterministic replays as robustness evidence.

### Judge and diagnostics

Use simulator contacts and poses for labels. A success means the parcel **settles inside the tray, supported by its floor, and stays there** for a fixed final observation window. Check the projected corners against the true inner boundary using only a small numerical tolerance. Require sustained support/low linear and angular speeds so a parcel momentarily inside, perched on the rim, or still bouncing does not qualify. Start with a **3 s** horizon and **0.25 s** final dwell, verify on smoke clips, and freeze. Define numerical settling tolerances independently of any material advantage. Log if the endpoint is unresolved.

Track these distinct outcomes:

- **No tray contact:** log short, long, or lateral miss using the flight trace.
- **Tray contact without retention:** distinguish bounce-out, skid-out, or rim interference when supported by the trace/video.
- **Retained.**
- **Unresolved or mechanically invalid:** separate late settling from setup/solver faults. State the retry policy in advance; don't relabel or silently discard failures.

Log first tray contact body/time, first floor contact if any, actual pose and velocity around impact, max rebound, final pose, speed, support and containment checks, and time to settle. Use retention as the primary result. Do not call simulated impact speed or impulse evidence of damage. Hypothetical material value should come mainly from **post-contact differences**, not materially identical free flight or an invalid release.

## 5. Compare strategies fairly before training

### A. Is adaptation useful at all?

Select the following from development outcomes, then evaluate the frozen choices on matched, fresh perturbations. A material-specific choice from this stage is a **calibration oracle within the tested action family**. It is not a learned result or an upper bound on all controllers.

1. **Best shared speed and angle:** search all common feasible pairs, maximize retention across settings, and break ties with a predeclared robustness surrogate such as retention of neighboring actions, then lower speed. Give this baseline the full action family. The no-probe rule needs no random action. If known task context varies later, also allow a strong no-probe rule to use it.
2. **Shared angle, setting-specific speeds:** at each candidate angle find each setting’s best speed, then choose one common angle that maximizes aggregate retention. Evaluate the chosen angle and the per-setting speeds; this asks whether we can keep the eventual model speed-only.
3. **Setting-specific speed and angle:** choose the best pair per setting. Evaluate the benefit of adding angle over the speed-only selector.

A single nominal rollout per cell is only a screen. Look at adjacent speeds and angles for usable action regions, and challenge a suspiciously weak shared result: if an obvious intermediate action could bridge the gap, add **at most two shared candidates** and test them on *all* settings before locking the strategies. Recheck the top shared alternatives under development perturbations if the nominal winner is tied or brittle. Don't let an oracle select its action using the same perturbations on which it is scored. If confirmation reveals an obviously better shared recipe that wasn't selected fairly, report the comparison as inconclusive rather than claiming adaptation wins.

Use **three fresh matched confirmation perturbations per setting per strategy** as an initial budget (up to **81 executed launches** for the three strategies, before adding the descriptor baseline). Deduplicate identical action/setting/perturbation rollouts if a result is reused, and report that reuse. Report paired wins/losses and retention by setting, not just a pooled average. Do not treat repeated launches within a setting as independent evidence about new parcel types.

**Stop if** the family can't produce robust successful launches for individual settings, the shared launch is close to the oracle in actual retention, or most misses happen without tray contact. If meaningful gaps only come from one extreme cell or one lucky perturbation, call it inconclusive. Before confirmation, agree on an engineering go/no-go margin based on failed transfers the team would care about. A provisional screen is **at least a 10-percentage-point retention gain overall, supported across at least two settings and more than one perturbation**, with no major loss on another setting. This is a resource decision rule, not a statistically established effect or a reason to change the tray.

### B. Do simple RGB measurements already recover the gain?

Build a cheap selector using the measured skid and rebound. For the first comparison, use **regularized outcome prediction or interpolation** on these two features and the launch parameters, with outcome supervision from the pilot launches. This is a small baseline fit, not deep learning. Alternatively, calibrate a simple contact model against the two probe tracks, then simulate candidates in that *estimated* model; report its online compute separately. Do not hand the method the true test setting.

Hold out **entire parameter combinations** during this diagnostic, including all their rollout labels and probe repeats. With only nine settings, grouped leave-one-setting-out predictions are exploratory; the grid was designed on these cases. Fit feature scaling, interpolation/model parameters, and any calibration rules on the other settings only. Have the selector choose among the same candidates and execute its choice with the same confirmation perturbations (up to **27 additional launches**). Use a no-probe shared recipe selected from those same training settings for that comparison (up to **27 more** if none can reuse an identical rollout); keep the full-grid shared recipe above as a separate, strong calibration reference. Report interpolation versus corner extrapolation separately where applicable. In a later prospective test, freeze the method and hold out fresh combinations from all development.

Optional diagnostic: feed **the true configured parameters** to a separate privileged scorer, or rerun candidates with the known setting on independent development conditions. This helps distinguish an insufficient action family or outcome model from an RGB measurement problem. Label it privileged. It cannot be presented as a deployed camera baseline or used to choose an action for the RGB method.

**Do not train an encoder if** the two-number method already gets close to the per-setting reference in executed retention. Probing may still be valuable, but temporal representation learning has no demonstrated job to do. If the descriptor is weak, identify why before blaming the summary: missing frames, poor tracker, too few training settings, weak fit, or a probe performed at irrelevant impact speeds are not evidence for a GRU. Inspect paired cases. A useful lead would be repeatable failures even with reliable simple feature estimates, alongside a cue in the RGB clips that the measurements discard (for example, a repeatable difference in how the box rotates or rebounds after the drop). Do not assume that cue exists.

## 6. If and only if the pilot justifies learning

Recommend a small separate learning study only if there are **good actions per parcel, a robust gap over a strong shared launch, and a plausible remaining gap after the measured-feature baseline**. Collect fresh contact combinations across the validated ranges, with distinct train/validation/test combinations rather than a clip-level split. Keep test settings, probe repeats, and outcomes out of fitting, hyperparameter selection, and candidate design. Avoid making a claim about basketballs versus bricks or changing trays from same-shape, same-liner data.

- **Learned model:** same two RGB probes → frozen DINOv2 frame features → small temporal encoder and compact embedding (e.g. 8 values). Embed probe clips separately and concatenate their summaries, or otherwise retain probe identity without giving the encoder command telemetry. Feed the summary plus candidate launch action and any shared known release context to a small MLP that predicts retention probability. Train using actually executed source launch labels, including misses. Start with downstream supervision; no requirement for VICReg or physical property labels.
- **Core controls:** best shared/no-probe launch; measured RGB skid/rebound fed into a comparable scorer; informative probe frames or pooled features from the same clips; ordered video. The question about probe availability and the question about temporal modeling are separate. Use the same task information, action candidates, source trials, and validation allowance for comparable methods.
- **Test:** on each held-out setting, acquire the fixed probe allowance, choose one candidate, and execute it on a fresh matched release. Report retention, failure modes, per-setting paired differences, and probe/selection/execution costs. Do not use test launch outcomes to adapt or silently retune. Prediction accuracy is secondary to whether the selected launches land and stay in the tray. If a simple method already wins, report that result rather than expanding the physical model to make deep learning necessary.

## 7. Implementation and deliverables

Suggested organization: `configs/pilot.yaml`, simulator scene/reset module, probe and launch scripts, RGB measurement module, judge, campaign manifest, analysis script, and README. Provide CLI entry points or documented commands for `doctor`, `smoke`, `screen`, `confirm`, and `report`. Keep large videos/runs out of source control. Make collection resumable from stable episode IDs and verify resolved configs on resume.

Save a manifest with package version, solver/step, scene hash, contact settings, episode role, candidate ID, nominal and actual release conditions, perturbation ID, timestamps, metrics, invalid reasons, and video paths. Keep raw per-step geometry separate from model-visible RGB. Log run time and render a few representative outcomes, every disputed decision, and the probe grid. Initial validation should check a free-flight trace, RGB amplitude calibration, reset isolation, first-contact logging, and the judge on a known retained parcel and a clear miss.

Deliver one report containing:

1. Frozen config, runnable commands, sample clips, and measured run time.
2. The nine-setting probe table and tracking quality, with all settings labeled as simulated contacts.
3. A speed-by-angle retention map per setting, including distinct miss versus escape outcomes.
4. Fresh matched results for the shared, speed-only adaptation, joint adaptation, and two-number RGB selector, with honest uncertainty about the limited settings.
5. **One decision:** stop, fix a specific feasibility/measurement problem, or propose a small learned-representation study. If stopping, say which baseline or bottleneck removed the opportunity.

Start by implementing and verifying the reference scene and the two probes. Then run the bounded launch screen and comparisons. Do not build an arm, train a network, or run another geometry/contact sweep to rescue a negative pilot.

Relevant primary sources: [PyBullet Quickstart](https://github.com/bulletphysics/bullet3/blob/master/docs/pybullet_quickstart_guide/PyBulletQuickstartGuide.md.html), [PyBullet restitution example](https://github.com/bulletphysics/bullet3/blob/master/examples/pybullet/examples/restitution.py), [TossingBot](https://arxiv.org/abs/1903.11239) for learned throwing, and [DensePhysNet](https://arxiv.org/abs/1906.03853) for visual physical representations from dynamic interactions. These are related work, not evaluated baselines or evidence that this experiment is novel.
