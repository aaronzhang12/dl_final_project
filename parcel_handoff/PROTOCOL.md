# Parcel pilot execution protocol

Authorization: Aaron requested the parcel pilot, then authorized faster sampling
and autonomous routine measurement repairs/continuation within the supplied pilot
bounds. This protocol does not authorize neural training or an expanded scientific
sweep. Use local CPU execution given the measured throughput; no Oscar allocation
is needed. Preserve all previous attempts, including negative findings.

Current measurement repair: 18 fixed probes at 640×480, tighter fixed orthographic
views, slide 240 fps/drop 120 fps, unchanged physics and commands. Accept skid
measurement for the calibration diagnostic only if all three levels have <10%
relative error against a same-window trace fit, no clipped foreground, and no
substantial rotation. This development audit is not a prospective accuracy claim.
Censor sub-resolution rebound. Do not use traces as selector inputs.

Launch feasibility: six diagnostic episodes, three predefined cases each at
240/480 Hz for equal 3 s duration. Cases: 20°/aim .63 middle contacts (candidate
success), 0°/aim .75 with middle friction/high rebound (hard bounce), and
20°/aim .75 middle contacts (perching/near-threshold). Do not change geometry,
contact range, solver iterations, judge or candidate list in response to scores.

Screen: 135 launches, nine settings × the original 15 actions. Freeze dimensions,
physics, 3 s horizon/0.25 s dwell and existing settling tolerances. First evaluate
the nominal table, then apply stop rules below. At most two additional shared
candidates tested across all nine settings (18 episodes), if an intermediate common
action could bridge a suspiciously weak shared result. No per-setting candidates.

Strategy selection: maximize retained count. For nominal ties use mean retention
of immediate neighbors in the 3×5 angle/aim grid, then lower actual speed, then
stable candidate ID. Setting-specific strategies use the same tie order within
each setting. Shared-angle strategy chooses per-setting speeds at each angle,
then the angle with most aggregate successes, neighboring retention, lower mean
speed, and lower angle. All choices precede confirmation.

If shared nominal choices are tied/brittle, at most 54 development launches:
top three shared candidates × nine settings × two fixed development perturbations.
Choose shared on development retention, breaking ties by the original ranking.
Development errors must not be reused as fresh confirmation evidence.

Perturbations: a saved table generated with seed 17012026, independent rows for
each setting/repeat, uniform y/z offsets in ±.005 m, yaw ±2°, speed multiplier
in [.98,1.02]. Two development repeats and three separate confirmation repeats.
All strategies share a setting/repeat row; commanded actions exclude future errors.
No nominal or development perturbation chooses an action after confirmation.

Confirmation: up to 81 rollouts for three strategies plus 27 RGB-selector and
27 grouped shared-baseline rollouts; deduplicate exact setting/action/perturbation
matches and record each strategy's reuse. Grouped RGB fitting leaves out complete
settings, fits scalers on other settings only, and never sees held-out outcome
labels. If adaptation fails the first gate, do not spend descriptor-confirmation
budget. No automatic retries. Reservations/failures consume the stage cap.

Practical gate: at least 10 percentage points gain in retained transfers across
27 paired confirmations, positive gains in at least two settings and more than
one repeat, and no setting losing more than one of its three transfers. Stop if
individual settings lack successful actions, most misses lack tray contact, the
shared policy is close to oracle, or the apparent effect depends on a single
extreme setting/lucky repeat. Report an inconclusive comparison if the shared
baseline is evidently underselected. Do not rescue a negative result by retuning
hardware, contact settings or the success criterion.

## Closure — 2026-11-17

Closed after the 135-launch screen: two settings have no retained action, and the
only nominal adaptation gain is confined to the high-friction/high-rebound cell.
No shared challenge, development, confirmation or training follows this stop gate.
See `results/report.md`; preserve remaining allowances as unused.
