# No-training liquid pilot

Authorized by Aaron on 2026-11-15: switch from cloth to liquid; autonomously check
resources, diagnose and retry recoverable failures without per-job confirmation.
Earlier cloth budgets and ledgers remain unchanged. No training or feature extraction.

Operational ceiling chosen for this bounded pilot: eight one-GPU allocations,
20 minutes/32 GiB/four CPUs each; 96 attempted episodes including failures.
At most two diagnosed infrastructure/launcher retries, charged to these caps.
Scientific tuning is limited to the requested smoke adjustments, never scored data.
Unknown submissions must be reconciled, not retried. Authentication stays human.
Stages: smoke (9 episodes initially); at most one common angle/endpoint adjustment;
6 scored probes + 30 scored pours; at most 6 interpolated shared-recipe checks;
conditional privileged-feedback calibration/evaluation (at most 12 episodes).
Stop on feasibility or observation failure. No larger campaign.

Source audit: SoftGym bb383f64cd488062587714abbae38f27ed9f2457.
Python fluid_env.py packs viscosity at index 3. C++
PyFlex/bindings/softgym_scenes/softgym_fluid.h assigns it to g_params.viscosity.
Contrary to stale Python comments, cohesion is separately assigned from index 2;
adhesion/surface tension are parsed but not assigned here (global defaults apply).
Time step .01 s; fluid scene uses 2 substeps/4 iterations. Commands are increments,
clipped to .015 rad and .01 translation per step; rejected collision actions do
not move the cup. Actual shape states and poses must accompany commands.

Available repository roles are experiment_planner, oscar_operator, results_reviewer;
these calibration-specific templates are not installed under .codex. Execute their
planning, operation and visual review responsibilities sequentially for this pilot.

The source fill/geometry is fixed. Independently reconstructed deterministic grids
are reproducibility checks, not independent randomized trials. Exact exposed states
are restored without stock set_state's five hidden steps; internal solver state is
not fully exposed. RGB is unannotated; particle diagnostics are never encoder input.

## Completed pilot disposition

The pilot is closed at its feasibility gate. See
[the results report](results/pilot-v1/report.md) and
[actual clips and frames](results/pilot-v1/index.html). The 60-degree endpoints
transferred nothing; the one permitted 80-degree check delivered 38.19–47.40%
across tested holds, below the 50% target. No scored grid or training was run.
The remaining reservation is not authorization to continue a new angle sweep.

## Authorized duration follow-up

Aaron authorized a matched longer-hold diagnostic after discussing the unresolved
time-versus-angle question. Job 9147267 completed six pours at 80 degrees with
2/8-second holds and historical hashed starts. Longer holds added zero particles
for all three settings. See [the follow-up report](results/hold-duration-v1/report.md)
and [clearer side-view recordings](results/hold-duration-v1/index.html). This
diagnostic is complete and closed; no walls, physics or primary camera changed.
