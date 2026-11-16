# Autonomous liquid feasibility search, 2026-11-16

Aaron authorized broader experiments and larger allocations without further resource
confirmation. This explicitly supersedes the closed v1 scientific limits for a new
search, while preserving its results and ledger. No training or feature extraction.

Coordinator ceiling: six single-GPU allocations, 60 minutes, 32 GiB/four CPUs each;
240 attempted episodes including failed reservations, at most two diagnosed retries.
Use search_campaign.py, immutable pushed commits, locks and provenance. Review
actual outputs between batches. No held-out tests; all settings remain exploratory.
Stop when the evidence answers the question or the cap is exhausted; do not continue
until a favorable result appears. Report every plan, failure and revision.

1. Fix the usable dose range: matched source states, original viscosity 2/6/10,
   common candidate angles 82/85/90 degrees, holds 0/1 s; common 1.6 s ramps
   (90-degree smooth ramp remains under the .015 rad per-step clip). 18 pours.
2. If original settings are nearly interchangeable, screen a declared wider
   viscosity range (up to 100, fixed other coefficients) under one common scene
   and motion. These remain dimensionless simulator settings, not real liquids.
   Include probes and measure whether differences are visible and useful.
3. Freeze a five-hold family resolving the target and evaluate two reproducibility
   replays on the chosen exploratory settings. Cross-replay shared versus per-setting
   selection, signed/absolute error, spill, boundary sensitivity, and elapsed time.
4. Challenge any gap with a better shared interpolated hold and a privileged
   receiver-count feedback cutoff before recommending learning. Separate calibration
   from its evaluation, and count the three-second probe cost.

Thin walls are not the first change: preserve geometry to isolate angle/time and
viscosity effects. Source/receiver interiors and all timing remain explicit.
If the range must change or a feasibility issue appears, record it before the next
batch; never describe revised exploratory data as held-out confirmation.

## Initial launch status

The first preflight on 2026-11-16 reached Oscar but SSH rejected authentication
with `Permission denied (keyboard-interactive)`. The established `oscar-login009`
route failed at the same `oscar` proxy. No allocation or submission intent was
created; the new ledger has zero reservations. Authentication requires Aaron to
restore access; no Duo response or credential handling was automated.

Local tests passed for the closed-campaign guard, six-job/240-episode ceilings,
unknown-submission reconciliation requirement, duplicate-plan rejection and
all 82/85/90-degree ramp increments staying below the pinned controller limit.
