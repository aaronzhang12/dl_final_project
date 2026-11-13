# Learning-v1 execution report

Status: probes successful; first learning allocation failed before feature
extraction. No model training results and no automatic retry.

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
