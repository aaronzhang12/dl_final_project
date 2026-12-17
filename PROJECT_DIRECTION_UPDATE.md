# Cloth project update: placement pilot completed; seeking a better next direction

Prepared November 15, 2026. This is a standalone update for another GPT session.
It includes the latest completed experiment, not just the earlier partial run.

## What we need help deciding

We are four students doing a deep learning final project on cloth material learning.
We have spent a lot of time searching for a manipulation task where a short visual
probe of the material would meaningfully improve the action choice. A recurring
problem is that a stronger shared scripted motion works well across the materials.
We want an independent assessment of whether to pivot the learning objective,
choose a fundamentally different task, or finish an honest limited/negative study.
Please do not default to another trajectory sweep or invent a stricter success
threshold merely to make our shared baseline fail.

## Original idea and reusable infrastructure

The intended pipeline was fixed lift-release and pull-release probe clips → frozen
DINOv2 frame features → compact GRU material embedding → candidate-motion scorer →
choose and execute one open-loop manipulation. Probe commands are fixed across
materials and recorded for reproducibility; they are NOT encoder inputs. Candidate
motion parameters may enter the downstream scorer. Geometry/material labels may
be diagnostic records or explicit supervision, but are not deployed RGB inputs.

The proposed representation objective paired lift and pull embeddings from the same
material, with agreement, variance and covariance penalties. That objective does
not guarantee physically meaningful factors or useful action selection. We have
simulation, probes, recording, DINOv2/GRU/predictor infrastructure and an earlier
small debugging experiment, but no established held-out-material learning result.
We deliberately did NOT train a new model for this placement feasibility study.

Working resources:

- SoftGym/PyFlex with NVIDIA FleX on Brown Oscar GPUs via Apptainer.
- A rectangular 48×32 particle cloth, spacing .00625, width approximately .29375
  in simulator coordinates. We have not established a physical fabric calibration.
- Two scripted point pickers, known two-corner grasps, precomputed motions and one
  release. The interface is not a validated multilayer cloth grasp.
- Fixed physics aside from selected stiffness coefficients; rendered cloth-only RGB
  probes, diagnostic top/side images, particle geometry and command telemetry.
- Reproducible Git snapshots, bounded job runners, provenance and HTML comparisons.
- No real robot, learned feedback controller, or newly implemented aerodynamic model.

## What we tried before this placement pivot

Ordinary flat half-folds often worked well under one common trajectory. Broader
trajectory searches, hanging laydown followed by folding, and speed/duration
variants produced some material-dependent differences, but stronger shared motions
usually captured most of the benefit. Small score differences did not always mean
meaningfully different usable folds.

A seven-task screen also included disturbed-start folding, raised-release folding,
faster folding, spreading compressed cloth, hanging folding and second folding.
Some hard-looking tasks were simply poorly served by the available motion family.
Second-fold experiments had grasp/interface problems; those are not evidence that
material embeddings would fix them. The general lesson is that difficulty alone,
or differing best candidates in a weak grid, does not establish useful adaptation.

Cross-interaction response prediction was discussed as an alternative, but has not
been implemented or validated. It would ask whether observing one fixed interaction
predicts response to another, without requiring an action-selection advantage.

## Latest task: suspended cloth placement

The practical motivation was staging fabric flat on a marked work area for a later
operation. Both spreading and target placement matter: a flat cloth off target is
not ideal, and a centered heap is not a successful placement.

We first audited historical hanging-laydown runs. Some soft cloths already touched
the table at the original hanging start, so those results were not clean matched
comparisons. We corrected the common pickup height and verified clearance before
running the new grid.

Actual motion:

1. Start with the canonical rectangular cloth on the table; grasp two corners on
   one edge, not four corners holding a horizontal sheet.
2. Lift that edge over 2 seconds to height .42 and hold 1 second. The cloth hangs
   vertically. Verify the lowest particle is above .015; equal picker height alone
   is insufficient. Share saved suspended state across candidates within a material
   and replay.
3. Execute a 2-second direct or swept laydown toward a fixed horizontal release
   point. No contact-triggered replanning or intermediate reset.
4. Release once, then allow 1.5 seconds of settling.

Six candidates: direct/sweep × low/middle/high release. Absolute picker release
heights are .025/.065/.105. Horizontal release location and target footprint stay
fixed. Direct motion slows to a stop before release. Sweep adds a quarter-width
backstroke over .4 seconds, then a 1.6-second forward pass, releasing with forward
velocity about .20 simulator units/s. It is a motion-shape comparison, not an
independent velocity experiment. Actual release positions/velocities were checked.

Four calibration materials:

| Material | Stretch stiffness | Bend stiffness | Shear stiffness |
|---|---:|---:|---:|
| Firm | .8 | 1 | .9 |
| Bend-soft | .8 | .03 | .9 |
| Stretch-soft | .2 | 1 | .9 |
| Both-soft | .2 | .03 | .9 |

The scored grid is 4 materials × 6 actions × 2 replays = 48 outcomes, now complete.
These are calibration configurations reused across prior studies, not held-out
materials. Reset construction is deterministic; replays check reproducibility,
not independent robustness to varied starting conditions. Internal solver state
is not fully exposed, and numerical outcomes are not bitwise identical.

## Scoring and visual interpretation

We project the actual mesh triangles onto the tabletop and rasterize their union
against one fixed canonical rectangular target. Overlapping layers count once.
We report separately:

- Target coverage: intersection / target area.
- Outside-target fraction: outside cloth footprint / total cloth footprint.
- Footprint IoU: intersection / union, used to rank candidate actions.
- Projected area relative to canonical area and height extent as diagnostic proxies.
- Actual final top AND side renders for wrinkles, curls and bunching.

IoU alone does not certify flatness. A centered wrinkled cloth can outscore a flat
shifted cloth. We did not fix this by tuning arbitrary metric weights. We inspected
shape and placement separately. Our predeclared qualitative staging criterion was
largely flat, continuous cloth without obvious rolls/bunching requiring spreading.
There is no independently justified numerical overhang tolerance for the downstream
application, so we cannot honestly declare minor overhang a binary failure.

## Completed results

| Material | Best action in BOTH replays | Best IoU, replay 0 / 1 | Shared sweep-middle IoU, replay 0 / 1 |
|---|---|---|---|
| Firm | Sweep-middle | .9831 / .9803 | .9831 / .9803 |
| Stretch-soft | Sweep-middle | .9719 / .9704 | .9719 / .9704 |
| Bend-soft | Sweep-high | .9811 / .9890 | .9239 / .9204 |
| Both-soft | Sweep-high | .9633 / .9647 | .8984 / .8974 |

Choose actions on replay 0 and evaluate on replay 1:

- Best shared action: sweep-middle, mean IoU .94213.
- Per-material choice: mean IoU .97610.
- Gain: .03397, or 3.40 absolute percentage points.

Reverse selection/evaluation:

- Shared: .94433; per-material: .97485.
- Gain: .03052, or 3.05 absolute percentage points.

Both directions select the same shared and per-material actions. This is a
repeat-tested reference for available opportunity, not a learned result or global
optimum. It does show a repeatable ranking reversal in this bounded grid.

Visually, however, sweep-middle already leaves all four materials broadly flat.
The sweep removes direct-placement curls/wrinkles. Higher release mostly improves
alignment for the two bend-soft materials, rather than rescuing a heap or a failed
spreading attempt. Raising release for every material hurts firm/stretch alignment.

For example, in replay 1, bend-soft coverage improves from .9555 to .9906 and outside
fraction falls from .0383 to .0017 using high instead of middle. Both-soft coverage
improves from .9429 to .9794 and outside fraction falls from .0511 to .0153. These
are real improvements, but both middle-height outcomes look plausibly usable for
broad staging. There is no demonstrated material-conditioned increase in usable
placement count under a defensible fixed binary rule.

Operational note: the initial job produced 34 valid outcomes before FleX failed to
initialize CUDA on the next episode. An explicitly bounded recovery completed the
14 missing outcomes without changing scientific execution. Saved bend-soft start
state was reused by hash; source jobs and failure remain recorded. CUDA checks
passed before/after recovery. Original root cause remains unknown; it was not a
reported OOM or time limit. Recovery ran on another node, which is a comparison
limitation. All 48 final top/side render pairs were reviewed.

## Current assessment and constraints

Our current recommendation is to stop expanding this placement grid. The experiment
found a better common controller and a modest repeatable alignment benefit, but has
not established a compelling need for a learned material-conditioned selector.
This does NOT prove that material learning or cloth manipulation is pointless.
It means this task/action family has not justified the original project premise.

We want a practically motivated question with a credible learning signal, reuse of
existing infrastructure, and a small falsifiable pilot before another campaign.
Material response should remain central rather than primarily learning environmental
variation. A strong informative hanging-image baseline must be retained; do not
weaken it to help temporal encoding. A GRU is optional, not something we need to
justify at all costs. Count probe acquisition time if claiming operational savings;
probing once for a batch of fabric is different from probing for a one-off placement.

Remaining time and compute budget are not specified here. Do not assume a large
new corpus, new simulator physics or a full controller project. No strong novelty
claim has been established; proposed ideas need comparison with actual prior work.

## What we want from you

Please give an independent, decisive recommendation, including the possibility of
changing the learning target rather than searching for another manipulation task.

1. Is the central bottleneck our task/action family, material model/range, or the
   assumption that a useful representation must improve one-shot action selection?
   Separate evidence from hypotheses.
2. Rank at most three feasible next directions, including cross-interaction response
   prediction if warranted. Explain practical value and why each avoids simply
   recreating the universal-controller problem. Do not call an idea novel without
   evidence.
3. For each: specify observation, prediction/action, training targets, entire-material
   train/validation/test split, strongest cheap baseline, meaningful metric, and
   minimal go/no-go experiment with a stop rule.
4. State what existing data can answer versus what must be newly collected. Flag
   simulator limitations, static-image shortcuts, material-label leakage, and cases
   where failure would just reflect an inadequate controller.
5. Tell us whether a modest or negative-result final project is more defensible than
   another pivot. Recommend ONE immediate next step, not an open-ended task sweep.

Please challenge this assessment if the approximately three-point IoU gain actually
supports a useful project, but ground that case in a genuine application and fair
baseline—not a tolerance chosen after inspecting these results.
