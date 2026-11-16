# Shared experiment operations

- Read PROJECT_SPEC.md and cloth_transfer/docs/AUTOMATION.md before experiment work.
- Edit locally; use reviewed Git commits and pushes. Never scp code into an Oscar
  development checkout, overwrite a dirty checkout, force-push, or auto-pop stashes.
- Use the campaign runner for automated submissions. Never bypass its budget,
  locking, approval, duplicate, or provenance checks with a direct sbatch call.
- The approved calibration campaign permits at most three single-GPU allocations,
  ten minutes each, and 48 probe episodes including retries. No automatic expansion.
- Only calibration stiffness configurations may adapt: stretch/shear [0.1, 1.0],
  bend [0.01, 1.0]. Keep all other physics, protocol, camera, and sampling fixed.
- Models receive ordered RGB only; commands and geometry remain diagnostic records.
- Never use held-out test data to select experiments. Do not start folding/training,
  change executable code, or modify the simulator inside an adaptive campaign.
- Exception: Aaron explicitly authorized repairing failed job 8562895 and rerunning
  with more RAM. Record this through approve-repair; keep physics/material plans
  unchanged and retain the same total budget, counting the failed allocation.
- Use a dedicated campaign branch for config/report commits; no automatic merge to main.
- Protect credentials. Transfer public keys only. Never disable SSH host checking,
  automate Duo responses, store tokens in Git, or print private keys/auth files.
- Run computation in Slurm allocations, not Oscar login nodes. Poll at most once
  per minute. Resume known jobs rather than resubmit after network interruption.
- Reviewer must inspect rendered frames as well as numeric validity. Completed
  simulation is not proof of useful material discrimination.
- Subagent roles inherit parent permissions. They are workflow boundaries, not
  separate security sandboxes. If delegation is unavailable, execute sequentially.
- The next phase is authorized for local split/feature/GRU infrastructure and
  folding-pilot preparation. Keep it separate from calibration-v2; do not use
  that campaign's remaining reservation to launch folds or neural training.
  Full dataset collection and any new allocation budget require explicit approval.
- Aaron approved the proposed folding pilot: two single-GPU allocations, ten
  minutes and 32 GiB RAM each, 32 folds total (4 materials x 4 paths x 2 repeats).
  Use scripts/oscar_fold_campaign.py; no automatic retries or budget expansion.
  Keep watching until collection; provide actual rendered comparisons for review.
- After launcher failure 8568263, Aaron explicitly approved using the remaining
  folding allocation for a repaired repeat-0 grid. Record approve-retry; retain
  the failure and two-job cap. A second successful repeat needs new approval.
- Aaron approved one bounded remaining-trajectory diagnostic, fold-trajectory-v2:
  4 fixed calibration materials x 8 predefined paths x 2 repeats, 64 folds total,
  two 10-minute single-GPU jobs with 32 GiB each. No automatic retries or expansion.
  Keep physics/scoring fixed, preserve earlier campaigns, inspect rendered outputs,
  and apply the predeclared practical-gain/repeat-variation criterion before training.
- Aaron approved task-screen-v1: up to six single-GPU jobs, twenty minutes each,
  32 GiB RAM, and at most 300 episodes including failures; no training. Validate
  and visually review the smoke batch first, then queue independent frozen-plan
  batches together. Preserve all locks, budgets, provenance and duplicate checks.
  No automatic retries or changes to the simulator; review failures explicitly.
- Aaron authorized implementing/submitting layfold-v1: one 20-minute single-GPU
  job, 32 GiB RAM, four CPUs, 24 episodes (four calibration materials x six paths).
  Use the task campaign runner with a separate ledger. Precompute both motion
  phases; no intermediate resets, contact gates, or cloth-feedback replanning.
  Record top/side views and phase/contact diagnostics; no training or retries.

- Aaron approved layfold-v2 all in one: one 40-minute single-GPU allocation,
  32 GiB RAM/four CPUs, 64 episodes (four calibration materials x eight frozen
  paths x two repeats). Use the task campaign runner and separate ledger; no
  intermediate tuning, automatic retries, training, or budget expansion. Review
  actual renders and diagnostics before presenting conclusions.

- Aaron approved learning-v1: one 10-minute single-GPU job for eight matched
  probes, then one 20-minute single-GPU learning job; each 32 GiB/four CPUs.
  Reuse 48 existing same-height layfold-v2 folds, compare image-only, pooled
  video and frozen probe-GRU across two seeds. Review probes before learning.
  Calibration debug only; no test data, new folds, retries or budget expansion.
  Use oscar_learning_campaign.py with separate locks/ledger and pinned source.

- Aaron explicitly approved one additional 20-minute single-GPU learning job
  after failure9017010, with32GiB/four CPUs and Python3.11. Reuse the existing
  reviewed probes and folds unchanged. Record approve-repair, preserve the
  failure, and cap learning-v1 at three total jobs; no further automatic retries.

- Aaron approved layfold-v3: one20-minute single-GPU allocation,32GiB/four CPUs,
  32 episodes (four materials x four paths x two repeats). Fixed .42 pickup;
  vary only horizontal landing position and transition height. Use the task
  campaign runner and separate ledger; verify whole-cloth start clearance and
  review rendered comparisons. No training, retries, or automatic expansion.

- Aaron approved layfold-speed-v1: one 20-minute single-GPU allocation,
  32 GiB RAM/four CPUs, 48 episodes (four calibration materials x two fixed
  low paths x three durations x two repeats). Use the task campaign runner,
  preserve the frozen per-deadline decision rule in SUSPENDED_SPEED.md, and
  review actual renders. No training, retries, or automatic budget expansion.

- Aaron authorized the joint path/duration follow-up with "okay let's run it"
  after retaining both paths and adding intermediate durations. Bound this as
  layfold-timing-v1: one 20-minute single-GPU job, 32 GiB/four CPUs, 48 episodes
  (four calibration materials x two paths x 2.2/2.5/2.8 seconds x two repeats).
  Reuse existing 2/3-second endpoints with explicit cross-run provenance; follow
  SUSPENDED_TIMING.md. No retries, training or automatic expansion. Preserve the
  previous failed fixed-deadline finding; this is a revised joint-selection test.

- Aaron authorized the corrected-height placement smoke after the historical
  placement audit. Bound placement-height-v1 to one 10-minute single-GPU job,
  32 GiB/four CPUs, eight placements (four calibration materials x historical
  direct/raised release, one replay each). Common .42 pickup, shared exposed
  suspended state per material, whole-cloth clearance check, top/side renders
  and actual picker telemetry. No sweep, training, retries or automatic expansion.

- Aaron approved the six-action placement grid after sweep smoke validation:
  placement-grid-v1, at most two single-GPU jobs, 32 GiB/four CPUs each; smoke
  10 minutes/4 episodes then main20 minutes/48 episodes (52 total, no retries).
  Use the task campaign runner; collect and visually/mechanically review smoke
  before the frozen grid. Same .42 start, matched exposed states per material/
  repeat; report flatness, triangle coverage, outside fraction and IoU separately.
  No training, adaptive per-material tuning or automatic budget expansion.

- Aaron explicitly authorized completing the 14 missing placement-grid-v1 outcomes
  after CUDA initialization failure in job 9106967. Use approve-completion on the
  same ledger: one additional 10-minute GPU allocation, 32 GiB/four CPUs, exactly
  original cells 34–47; no automatic retries. Preserve the failed job, original
  52-episode reservation, and additional 14-episode reservation (66 total).
  Keep scientific execution unchanged and reuse the hashed bend-soft repeat-1
  suspended state. Add driver diagnostics inside the allocation only.

- Aaron authorized the liquid-pouring no-training pilot on 2026-11-15 and delegated
  routine resource choices and diagnosed retries without per-job reconfirmation.
  Use its separate campaign runner/ledger and the bounded operational ceiling in
  liquid_pouring/README.md. Preserve all cloth campaigns. Keep locks, duplicate
  protection, provenance, failure accounting and visual review. No training,
  DINOv2 features, larger campaign or unbounded retry loop.
- Liquid pilot v1 is now closed at the bracketing gate: 60-degree endpoints gave
  zero dose; the permitted 80-degree check reached at most 47.40% versus 50%.
  See liquid_pouring/results/pilot-v1/report.md. No scored grid or training ran.
  Preserve the closed ledger and failures; do not consume remaining reservation
  for a new scientific sweep without a newly authorized plan.
- Aaron subsequently authorized continuing the liquid diagnostic to distinguish
  hold duration from angle limits and improve visibility. Bound the continuation
  to 80 degrees, 2 versus 8 s holds, three settings: six episodes in one 20-minute
  GPU allocation, 32 GiB/four CPUs. One diagnosed retry may use the already
  authorized remaining retry allowance; retain total original caps and history.
  Record approve-continuation in the same ledger; reuse hashed job-9146370 starts.
  Add side RGB and clearly labeled particle cutaways without altering cup walls,
  physics, primary camera, or scoring. No training or further angle sweep.
- Duration continuation completed in job 9147267: 2 and 8 s holds at 80 degrees
  deliver identical 542/546/533-particle doses for settings 2/6/10. Clear side
  renders show the stream then its cessation. See liquid_pouring/results/
  hold-duration-v1/report.md. Continuation ledger is closed; no training ran.
- On 2026-11-16 Aaron granted broad autonomous experiment/resource choices for
  finding and critically evaluating liquid-pouring potential, with larger jobs
  and no further routine permission requests. New search-v2 authorization is
  recorded in liquid_pouring/SEARCH_V2.md: six GPU jobs up to 60 minutes each,
  32 GiB/four CPUs, 240 attempts including failures, two diagnosed retries.
  Preserve closed v1 ledger. Use search_campaign.py, review renders, test strong
  shared/feedback baselines, report all attempts, and do not train in this search.
