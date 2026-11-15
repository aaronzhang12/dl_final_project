# Liquid pilot: fix dose-range feasibility before learning

November 15, 2026. **Decision: fix a specific feasibility issue. Do not train.**
The smoke-tested hold-time family did not bracket the 50% target, including the
one permitted steeper-angle check. The pilot stopped at that gate; the 30 scored
pours and six scored probes were not launched. This is an incomplete feasibility
pilot, not evidence that liquid-conditioned learning cannot work.

[Actual probe clips, peak stills, final frames and plots](index.html) ·
[Measured endpoint table](metrics.csv) · [Campaign ledger](campaign-ledger.json)

## What ran

Fixed 1,152 equal-mass particles (8 × 18 × 8), one source and one receiver,
constant appearance, and deterministic initialization. No environment geometry/fill
randomization. Source inner width/depth .2452, receiver .2152; both wall heights
.22. Receiver center x=.28; corrected source floor center (0,.42,0). These are
simulator coordinates, not calibrated physical units. Receiver capacity was adequate
for the target; its observed fluid surface remained well below the rim.

Pinned SoftGym `bb383f64cd488062587714abbae38f27ed9f2457`, verified container and
PyFlex binary hashes, dt=.01 s, two fluid substeps/four solver iterations. The
[actual C++ fluid scene](https://github.com/Xingyu-Lin/softgym/blob/bb383f64cd488062587714abbae38f27ed9f2457/PyFlex/bindings/softgym_scenes/softgym_fluid.h)
assigns viscosity from scene parameter 3 and cohesion separately from parameter 2.
The stale Python comments claiming coupling do not match this build. Viscosity was
2/6/10; cohesion remained .1 and other parameters fixed. Adhesion and surface-tension
arguments are parsed but not assigned by this scene. These are simulator settings,
not water/oil/honey identities; solver-parameter assignment was verified from source,
not an unavailable runtime parameter getter.

The final camera was 480×480, position (.14,1.65,.9), angles (0,-.95,0), fluid
rendering. Probe: .25 s upright, .5 s smooth tilt to 15°, .25 s hold, .5 s return,
1.5 s recovery. RGB sampled at approximately 30 fps on the .01 s simulation grid;
full unannotated frames and timestamps retained. All three final smoke probes had
**zero particles outside the source at every recorded physics step**, including
transient exits. Saved exposed starts were restored exactly before each candidate;
internal solver state is not fully exposed. No independent repeat robustness was
measured; future repeats of this construction would be reproducibility checks.

Pour: fixed bottom-center pivot, smooth 1.5 s tilt/return ramps, 0 or 2 s hold,
3 s upright settling. Actual poses reached the requested angles without clipping
or rejection in both completed smoke batches. The corrected 60° batch delivered
0% for every endpoint; the single steeper check used 80°.

## Measured 80° endpoints

All numbers except time are percentages of initial fill; error is in percentage points.

| Setting | Hold (s) | Dose | Signed error | Absolute error | Outside | Final source | Afterflow | Total time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 38.80 | -11.20 | 11.20 | 0 | 61.20 | 26.65 | 6 |
| 2 | 2 | 47.05 | -2.95 | 2.95 | 0 | 52.95 | 0.00 | 8 |
| 6 | 0 | 38.63 | -11.37 | 11.37 | 0 | 61.37 | 28.21 | 6 |
| 6 | 2 | 47.40 | -2.60 | 2.60 | 0 | 52.60 | 0.00 | 8 |
| 10 | 0 | 38.19 | -11.81 | 11.81 | 0 | 61.81 | 27.86 | 6 |
| 10 | 2 | 46.27 | -3.73 | 3.73 | 0 | 53.73 | 0.00 | 8 |

[Endpoint dose/outside plot](dose-curves.png) connects measured endpoints only;
it is not an interpolated or five-hold scored curve. The 2 s recipe was best for
all three settings among these two candidates. No endpoint reached 50%; this
establishes failure to demonstrate the required bracket, not a proof about every
unexecuted intermediate hold or a newly invented binary dosing tolerance.

Actual final renders show liquid retained in both cups without obvious exterior
spill. Source + receiver + outside counts reconcile exactly. Independent membership
recomputation from actual shape quaternions agrees at every sample; the stock broad
endpoint membership gives identical counts. Receiver counts were constant throughout
the final .5 s for all six pours. ±.001 boundary changes leave all six doses and
outside fractions unchanged. A more aggressive .0033 inward erosion excludes many
floor-supported particle centers and changes dose substantially; it is unsuitable
as an interchangeable dose definition. Neither it nor outward expansion rescues the
missing target bracket. Full sensitivity records are retained in the manifests.

## Probe observation and baselines

The surface is visible in the corrected camera. A common RGB-only rule segments
blue pixels (B−R>8, G−R>3), fits the upper visible liquid boundary over columns
155–224, and measures recovery relative to the initial upright baseline. The cup
has the same fixed pose throughout recovery. Peak-still tilt is measured relative
to the white rim detected in the RGB image, not particle geometry.

At ±1 fitted pixel across the 70-column span, estimated recovery times are
.30/.43/.70 s for settings 2/6/10. At ±2 pixels all become .10 s; at ±.5 pixels
they become .50/.90/>1.50 s. Peak stills give projected surface-versus-rim angles
−5.17/−5.74/−4.54°. These are exploratory, pixel-sensitive measurements from one
clip per setting, not validated physical free-surface angles or evidence that video
beats a still. [Cue plot](rgb-cue.png) · [Actual filmstrip](probe-filmstrip.png).
No relationship to different optimal recipes was established.

**Replay-transfer comparison:** not run because smoke did not pass the bracketing
gate. No repeat variation or held-out generalization claim is possible.
**Between-grid confirmation:** not run; no scored-grid adaptation gap exists to check.
**Feedback benchmark:** not run for the same reason. The large zero-hold afterflow
(26.65–28.21 points after return begins) shows why any later level-feedback cutoff
must account for return dynamics. A proposed probe-based cycle would add 3 s to
pour time; there is no efficiency claim.

The specific unresolved issue is finding a common feasible motion whose hold range
actually spans 50% before freezing the five holds. No third angle, longer-hold
extension, new scored campaign, DINOv2 extraction or training was launched.

## Execution and accounting

| Job | Result | Actual allocated elapsed |
|---|---|---:|
| 9146166 | Missing Shapely; failed before simulation | 13 s |
| 9146203 | Dependency fixed; probe passed, pour collision near 29° | 30 s |
| 9146281 | Raised source; 9 valid 60° smoke episodes | 70 s |
| 9146370 | Recentered camera; 9 valid 80° smoke episodes | 69 s |

Four single-GPU jobs, each capped at 20 minutes/32 GiB/four CPUs; total actual
allocated elapsed 3m02s. Final batch used one L40S. Conservative reservations count
36 episodes including failures; 21 episode-process attempts occurred, comprising
19 completed simulation episodes, one rejected-motion simulation, and one import
failure. All failures and provenance remain recorded; the ledger is closed.

The planner/operator/reviewer role templates were reviewed; they are cloth-specific
and not installed as active local agents, so responsibilities were performed
sequentially. Aaron's new authorization removes routine per-job resource
reconfirmation for this bounded pilot and permits diagnosed retries. It does not
remove locks, budgets, provenance, authentication requirements or scientific stop
rules. Changes are on `aaron/liquid-pilot-v1`; no merge to main.
