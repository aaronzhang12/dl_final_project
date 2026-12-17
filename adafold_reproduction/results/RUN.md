# Oscar run of November 30, 2026

This is the early run log. The [completed Oscar comparison](TABLE.md) and [per-material results](comparison.json) cover all six arms.

The primary controls finished first. On the ten new cloth settings the shared motion averaged **0.7123 final IoU** and the reference triangle averaged **0.4061**. Both controllers started from identical geometry on every paired cloth. Each arm executed one physical fold per cloth because both the reset and motions are deterministic. The shared motion was selected in the earlier pilot. These are fixed-controller measurements. The learned-controller and probe comparisons require the completed entries in `TABLE.md`.

| Stage | Oscar job | Scope |
|---|---:|---|
| Build authors' physics fork | 9816769 | Isolated headless PyBullet installation |
| Generate corpus | 9816844 | 1,288 folds and 40 independent RGB clips |
| Full-network smoke | 9816875 | Two development rollouts, optimization and checkpoint |
| Planner and conditioning check | 9816930 | Source-only closed-loop simulation, physical scoring and frozen visual features |
| Fixed motion controls | 9817193 | Two deterministic trajectories across 19 cloth settings |
| GPU timing | 9817194 | 12 complete batch updates on an NVIDIA A40 |
| Reproduction training | 9817292 | 400 epochs in three checkpointed serial allocations |
| Reproduction evaluation | 9817293 | Same-cloth, same-start comparison of three controllers |
| Matched feedback-only fine-tune | 9817294 | 50 epochs |
| Matched video-conditioned fine-tune | 9817295 | 50 epochs |
| Correct and swapped video evaluation | 9817296 | Paired seeds for feedback only, own clip and donor clip |
| Validation and reporting | 9817297 | Check complete pairs, score intervals, hash checkpoints |

A fixed-control submission was initially rejected by Slurm because its completed setup prerequisite had expired from the scheduler's live cache. Accounting and queue history showed no allocation. The runner was updated to recognize completed jobs and then submitted job 9817193. Its ledger retains both records.

GPU measurement on a full, three-step training update was 0.187 seconds per effective batch of 32 after warm-up. The planner smoke used an RTX A5000. Its controller used weights from a wiring check and supplies no estimate of learned fold performance. All trained comparisons and matching criteria were frozen in commit `5a4934d` before the evaluations ran.

Across the nine historical coefficient settings, a fresh Oscar execution gave 0.7188 shared and 0.4096 triangular mean IoU. The older pilot recorded 0.671 for the same shared command on its original machine. This discrepancy is unresolved. All full-model comparisons use the newly executed Oscar controls and verify the starting-state fingerprints on the scoring machine. For the ten fresh settings the paired shared-minus-triangle difference was +0.3062, with a 95% percentile interval of [+0.184, +0.416] from 20,000 material resamples.

The source corpus finished in 3,476.85 seconds. The first 400-epoch training allocation started on an RTX 3090 with 12,542 training windows and 3,095,843 trainable parameters. A dependent Oscar publication stage saves the final verified result commit in the private project mirror, independently of the laptop or VPN.
