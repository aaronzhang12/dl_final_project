# Corrected-height smoke

Aaron requested the corrected-height version. One 10-minute single-GPU allocation,
32 GiB/four CPUs, eight placements: four calibration materials × historical
slow/direct and high_release. One replay per cell, NOT independent repeats.
No new sweep, model training, retries or full 48-case pilot in this authorization.

Campaign placement-height-v1; fixed batch placement_height via existing task runner.
Raise common pickup from .35 to .42. Preserve historical two-second placement,
release offsets0/.08, horizontal targets and1.5s settling. Fail rather than lower
or adapt the clearance test if any particle starts at/below .015. Particle-center
y~.005 is table contact; near-table percent counts y<=.015 at task start.

Each material's first action saves exposed PyFlex positions/inverse masses,
velocities, shapes, phases and picker ownership/inverse-mass bookkeeping. Its second
action restores these arrays before task start, verifies exact equality and records
the same file hash. Both execute identical pickup/hold commands first. Internal
FleX solver caches are not exposed/serialized; do not claim complete deterministic
simulator restoration or independent variation. Collection verifies saved and
recorded task-initial particle arrays. No reset or replanning during placement.

Actual picker positions before/after every step and finite-difference velocities
are logged. These distinguish command targets from realized tool motion, not
cloth velocity or contact forces. Both historical actions stop before release.
Capture real synchronized top/side renders at480 square each. The original
oblique renders remain untouched. Camera changes are diagnostic, not physics.

Review intended grasps, clearance, common starts, release coordinates, clipping,
settling and final renders before interpreting footprint scores. Reuse the new
triangle-union metric, not folding Q or particle splats. This smoke determines
whether correcting setup preserves useful outcomes; no robust adaptation claim
can come from its single replay per cell.

Local submission repair: the first attempt reserved the episode budget but failed
inside submission_script's resource validation before Remote.run/sbatch. It did
not create a remote submission intent or allocation. A dedicated one-time
repair-local-submission operation verifies no job/intent exists, records old/new
code, limits edits to launcher/tests/documentation, and reuses the same reservation.
It never deletes the ledger or expands the budget; any ambiguity resumes the
existing job rather than submitting another.
