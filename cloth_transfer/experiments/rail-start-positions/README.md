# Rail draping from matched starting poses

## Hypothesis

Does the release adjustment chosen in the [original pilot](../rail-copy-motion/README.md) still reduce overhang error when the cloth starts slightly closer to or farther from the rail?

For each start, A is the reference demonstration on firm cloth (bend 1.0, release offset 0.07). B uses the same motion on soft cloth (bend 0.03). C uses the same soft cloth as B with the release offset fixed at 0.105. Each target is compared to A at its own start. Error is the absolute difference in far-side particle share, in percentage points.

## Execution

Shift the settled flat cloth along x by −0.010, −0.005, +0.005 and +0.010 simulator units relative to the original start. Positive x points toward the fixed rail. These are four fixed sensitivity checks on one material pair, all using seed 0. Each of the twelve executions runs in a fresh process. Grippers grasp the same physical corners. The release positions are fixed relative to the rail.

Run `python3 cloth_transfer/experiments/rail-start-positions/run.py` from the repository root in Ubuntu. The [driver](run.py) writes each configuration under the ignored run folder and calls the existing local WSL launcher. The source config is saved in [config.yaml](config.yaml). The branch was `jaron/cloth-rail-pilot` at `a9fd0ea` plus the uncommitted rail implementation and optional starting x offset. The RTX 5090 ran FleX with the same local cloth-only build as the original pilot, and Mesa rendered the replays.

## Results

All twelve SoftGym runs completed. Within each row, A, B and C started with identical particle positions and grasped the same two corner particles. A and B executed identical gripper commands. Each replay has 130 frames.

| Starting x shift | A firm, far-side share | B soft copy | C soft, farther release | B error | C error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| -0.010 | 27.08% | 26.82% | 20.83% | 0.26 pp | 6.25 pp |
| -0.005 | 28.97% | 20.77% | 20.83% | 8.20 pp | 8.14 pp |
| +0.005 | 27.08% | 16.60% | 22.72% | 10.48 pp | 4.36 pp |
| +0.010 | 27.08% | 16.67% | 22.92% | 10.42 pp | 4.17 pp |

Mean absolute error across these four starts was 7.34 percentage points for B and 5.73 for C. The [twelve final poses](../../runs/20261130T185120522032Z-jaron-rail-matched-starts-088e2e67/final-poses.png) are saved locally.

## Interpretation and next steps

The fixed adjustment brought the soft cloth about six percentage points closer to its reference at both starts nearer the rail. At -0.005 the improvement was one particle out of 1,536. At -0.010 the copied motion already matched the reference within 0.26 points, and moving the release farther increased the error to 6.25 points.

Starting position matters for this material pair. Overhang measures how much cloth crosses the rail, so two runs can earn similar scores even when they hang differently. The next experiment would introduce a second demonstrated drape goal and test whether matching that goal calls for a different action.
