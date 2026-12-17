# Calibration v2 runtime repair

Job 8562895 failed on gpu2107 after 43 seconds. All sixteen episodes exited 134
with `buffer overflow detected`, before recording any frames. Slurm reported
FAILED (not OUT_OF_MEMORY), with batch MaxRSS 1501408K against a 16G request.

The snapshot introduced a long logical `PYFLEXROOT`. Pinned PyFlex constructs
asset paths using unchecked strcpy/strcat into 100-byte buffers in
`bindings/pyflex.cpp` and `bindings/opengl/shadersGL.cpp`. The snapshot prefix alone
exceeds that capacity. This explains a concrete overflow path; the GPU rerun is
the integration check, not the local tests.

Repair: bind the unchanged, pinned SoftGym source read-only at `/softgym`, use
that path for both import verification and PYFLEXROOT, and reject overly long
paths before loading PyFlex. No simulator rebuild, physics, probe command,
camera, material, or frame-sampling changes. Increase RAM to 32G as requested;
explicitly request four CPUs in the submission command.

Aaron authorized fixing and rerunning this failure. The campaign records a
one-time repair approval with old/new Git SHAs. The original failed allocation
and 16-episode reservation remain; the rerun consumes the single retry and a
second 16-episode reservation within the existing 3-job/48-episode ceiling.

Local validation: 39 unit tests pass, including a long-path regression and
repair-approval/budget tests; shell syntax and Git whitespace checks pass.

## Rerun outcome

Job **8565940**, commit `7629c63`, completed with Slurm exit `0:0` in **1m36s**.
Requested 32G/four CPUs; batch MaxRSS was 1587648K (about 1.51 GiB). All 16
episodes passed collection checks: 180 steps, 32 model frames, 55 diagnostic and
debug frames, identical command fingerprints per probe, verified image/source
provenance, intended grasps/releases, valid resets, and no reported camera clipping.
The successful short-path rerun supports the path-overflow diagnosis; extra RAM
was not needed to accommodate the measured resident memory.

Downloaded gallery (local repository-relative path):
`cloth_transfer/runs/campaigns/calibration-v2/cloth-c-calibration-v2-2/screen/index.html`.
The campaign dashboard is `cloth_transfer/runs/campaigns/calibration-v2/index.html`.

Representative frame review (not a full review of every clip): baseline and
mixed_soft lift at 0.87s show different curvature and cloth footprint. At 1.16s,
baseline retains a folded/raised left region while mixed_soft is much flatter.
Pull at 1.16s has a subtler footprint/stripe-position difference. These model views
show cloth on black without the pickers. Baseline and baseline_repeat lift at
1.80s are similar but differ in the final left-edge wrinkle; repeatability is not
exact and should be quantified before choosing close material classes.

Mean particle distance from baseline, averaged over recorded particles/times
(diagnostic simulation units, not model inputs):

| Case | Lift | Pull |
| --- | ---: | ---: |
| mixed_firm | 0.005752 | 0.003606 |
| mixed_mid | 0.014851 | 0.008161 |
| mixed_soft | 0.041925 | 0.009661 |
| bend_soft | 0.011462 | 0.007339 |
| stretch_soft | 0.006484 | 0.004967 |
| shear_soft | 0.010248 | 0.007567 |
| baseline_repeat | 0.000873 | 0.000011 |

The baseline-repeat peak mean lift difference is 0.004883; subtle lift differences
need caution even though the mixed_soft separation is much larger. These are
calibration observations, not evidence of learned classification or generalization.
Stop here for the user's gallery review; do not automatically spend the remaining
allocation. Two allocations/32 episodes are reserved, including the failed run;
the single authorized retry has been used. Monitoring stayed active through final
collection this time; no persistent background agent service was installed.
