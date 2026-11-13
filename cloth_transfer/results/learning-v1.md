# Learning-v1 execution report

Status: approved repair job9017777 completed. Real DINOv2 features and both
image-only/pooled-video predictors trained for both seeds. GRU seeds failed the
variance gate, so their Stage B predictors were skipped. Original failed job
retained below; no further jobs submitted.

Frozen execution commit: `86afb1e`. Approved cap: two single-GPU allocations,
10 and20 minutes, 32GiB/four CPUs each, eight physical probes and no new folds.
Both allocation reservations are consumed, including the failed learning job.

## Probes: job9016746

Elapsed allocation time: **1m03s**. Eight of eight probes passed provenance, fixed-command, RGB allowlist, reset,
grasp/release and frame schedule checks. No clipped cameras. Exact matched
materials: firm(.8,1,.9), both_soft(.2,.03,.9), stretch_soft(.2,1,.9),
bend_soft(.8,.03,.9). Each has lift and pull,32 frames over1.8seconds.

Reviewed actual cloth-only images at0.58,0.99 and1.80s for all eight clips.
Bending-soft cloths lift less area early and retain different edge folds after
release; pull differences are subtler. No pickers or command graphics appear in
model frames. The runtime ledger records this evidence before job2 submission.

Local gallery: `runs/campaigns/learning-v1/cloth-l-learning-v1-0/screen/index.html`.
Original outputs remain on Oscar under `runs/learning-9016746/screen`.

## Learning: job9017010

Slurm FAILED, exit1:0, elapsed **16s**. Manifest construction succeeded. DINOv2 construction failed
while importing `dinov2.layers.attention`: the pinned official revision uses the
annotation `float | None`, which Python3.9 cannot evaluate. The previous import
check covered `hubconf` but not the lazily imported model implementation.
This is an infrastructure failure, not a learning or representation result.
No features or learned checkpoints were produced. All logs and the failed ledger
entry are retained; no resubmission is authorized by the original no-retry cap.

Repair preparation: use a separate Python3.11.11 environment with the same
PyTorch2.5.1+cu124, NumPy1.26.4, Pillow11.0.0 and unchanged official DINOv2
source/weight hashes. Add an early interpreter-version guard. Verified on Oscar: Python3.11.11, PyTorch2.5.1+cu124 and successful import
of `dinov2.models.vision_transformer.DinoVisionTransformer`, the exact lazy module
that failed. All89 local tests pass. Actual CUDA forward execution remains an
allocation check. The repaired execution snapshot must be separately recorded if a new
20-minute allocation is approved. Existing probes and folds can be reused.

## Important task limitation discovered before learning

The full eight-path pilot varied starting height. Restricting the comparison to
six paths with the same .42 hanging height removes that confound, but also removes
the differing best trajectories: outward_mid wins for every material.

| Material | Mean Q, outward_mid | Mean Q, next best clear_hang |
| --- | ---: | ---: |
| firm | -.33453 | -.40477 |
| both_soft | -.09643 | -.16541 |
| stretch_soft | -.30786 | -.39822 |
| bend_soft | -.11929 | -.25078 |

Higher Q is better. These are averages of the two existing layfold-v2 repeats,
not learned predictions. This candidate set offers no mean-quality oracle gain
over its shared winner. Any future learning run on this set is a wiring check,
not evidence that probe conditioning is needed. Do not interpret a trained model
matching the shared winner as a material-adaptation success.

## Approved repair outcome: job9017777

Aaron explicitly authorized one additional20-minute single-GPU job with32GiB
and four CPUs. `approve-repair` retained job9017010 and its old commit, recorded
new execution20269fa, and capped the campaign at three total jobs. Job9017777
completed; collection validated source, dataset/cache and checkpoint hashes.
Runtime: Python3.11.11, PyTorch2.5.1+cu124, CUDA12.4, NVIDIA L40S.

Actual data: eight physical probe clips, augmented into16 cached clip records
(two appearance contexts per material); eight initial-image contexts;48 existing
fold labels (24 train,24 validation). No new folds or held-out test data.

| Method | Seed | Selected epoch | Validation MSE | Selection | Mean measured Q |
| --- | ---: | ---: | ---: | --- | ---: |
| image_only | 0 | 25 | 0.001751 | outward_mid in all4 contexts | -0.213576 |
| pooled_video | 0 | 43 | 0.001999 | outward_mid in all4 contexts | -0.213576 |
| probe_gru | 0 | — | — | Skipped: variance gate failed | — |
| image_only | 1 | 21 | 0.001349 | outward_mid in all4 contexts | -0.213576 |
| pooled_video | 1 | 47 | 0.002002 | outward_mid in all4 contexts | -0.213576 |
| probe_gru | 1 | — | — | Skipped: variance gate failed | — |

The shared fixed trajectory achieves exactly the same mean Q, with zero regret
to the measured candidate grid in all four validation contexts. A best candidate
within this limited grid is not necessarily a good physical fold or an optimized
continuous trajectory. These are offline selections of recorded outcomes; no
new model-selected simulation episodes were executed. Validation also selected
epochs, so these are debugging diagnostics, not unbiased test estimates.

Both Stage A seeds stopped after15 epochs without an eligible checkpoint. The
maximum observed minimum per-dimension validation std was0.01803 for seed0 and
0.01200 for seed1, below the0.1 gate. This indicates inadequate variation in at
least one dimension, not proof that all dimensions are identical. With only two
training and two validation materials, these results do not establish whether
the intended GRU representation can work with an adequate source corpus. No
gate was loosened and no extra training attempts were made.

Reviewed actual saved final top/side frames at7.52s for all selected validation
folds: bend_soft shows better alignment; stretch_soft has larger layer overhang
and displacement. No success threshold has been declared. The diagnostic
composites are review artifacts, not model inputs.

Self-contained visual report: `runs/campaigns/learning-v1/results.html`.
Raw results and checkpoints: `runs/campaigns/learning-v1/cloth-l-learning-v1-2/`.

Next scientific decision: establish a fixed observable starting setup whose
trajectory family actually exhibits material-dependent optima before treating
this as an embedding-benefit experiment. More source materials are needed for
Stage A, but scaling training alone cannot create an oracle selection gain in
this fixed six-candidate grid. No further collection/training is authorized.
