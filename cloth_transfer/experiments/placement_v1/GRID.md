# Frozen placement grid

Authorized by Aaron's "okay let's do it" following the six-action proposal.
One10-minute GPU smoke (4 placements: firm/both-soft × sweep-low/high), then
one20-minute GPU grid (48: four materials × direct/sweep × low/mid/high × two
replays). Each32GiB/four CPUs. Total52 placements, no retries or training.
Existing corrected-height smoke already checked both historical direct endpoints.
Main grid repeats them in-job and includes the midpoint. Two-repeat initial-state
construction is deterministic; call them reproducibility replays, not independent
robustness trials. Episode and shared-state filenames include repeat IDs.

Use placement-grid-v1 via oscar_task_campaign.py. The runner blocks the main batch
until smoke is collected and reviewed. Frozen code/plan, locks, provenance,
duplicate prevention and budget checks remain. No per-material trajectory tuning.

Common .42 pickup (2s) +1s hold, same fixed canonical flat rectangle, timestep .01,
release target x=-.146875,z=±.096875. Picker y=.025/.065/.105. Whole cloth must start
above .015. Exposed state/grasp bookkeeping is shared per material/repeat; internal
solver state is not fully exposed. Fixed1.5s settling. No feedback or intermediate
reset during placement. True synchronized top/side renders and actual picker
position/interval-velocity telemetry retained.

Direct: historical smooth 2s move, stopping before release. Sweep: .4s smooth
backstroke in +x of quarter canonical width (~.07344), then1.6s cubic-Hermite
forward pass with initial velocity zero and final velocity(-.20,0,0). Both total2s.
No dwell before release. This is a motion-shape comparison, not independent velocity
control. Release immediately after the last grasped step; record actual positions
before/after the ungrasp step and the preceding grasped-step velocity. Reject
endpoint mismatch, clipping, bad grasp, clearance failure, or absent forward velocity.

Review rubric, declared before new outcomes: candidate should stage a largely flat,
continuous cloth surface on the target without an obvious doubled-over roll or
bunched region requiring manual spreading. Minor edge irregularities tolerated.
Target placement and shape judged separately; mark borderline cases, not forced
binary labels. No newly invented numeric acceptance thresholds. Blinded practical
labels should be assigned before revealing numerical winners where feasible.

Report triangle-union target coverage, outside-target fraction, IoU, projected
area/original area (spreading proxy, confounded by stretching), p95-p5/max height
extent (curl proxy, not a validated wrinkle detector), and actual top/side renders.
IoU is a ranking, never an automatic usable label. Do not combine these into an
adjustable weighted score. Corner/particle-to-target errors remain diagnostic.

Select shared mean-IoU and material-specific actions on one repeat; evaluate on
the other and reverse. Also identify shared usable-count baseline from the locked
qualitative review, retaining uncertainty/ties. No training/test claims. If a shared
candidate is good enough, stop; if any material has no usable candidate, stop the
action family; inconsistent/metric-dependent results are inconclusive. Only a
visibly useful repeat-supported advantage warrants an observation/learning proposal.
