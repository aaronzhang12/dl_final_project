# Can watching a container move help choose its first placement push?

**Watching both probes reduced executed final placement error by 9.80 mm** on 80 previously unseen container exteriors (paired 95% interval 8.56–11.19 mm). The target-aware shared action averaged 34.33 mm and the ordered model averaged 24.53 mm. The two observations supplied very different information.

## Which interaction helped?

| Observation available to the ordered model | Error after the selected push | Paired reduction from shared (95% interval) |
|---|---:|---:|
| Tray translation only | 38.47 mm | −4.14 [−5.29, −2.80] mm |
| Small off-center fingertip push only | 24.56 mm | +9.77 [+8.61, +11.05] mm |
| Both recordings | 24.53 mm | +9.80 [+8.56, +11.19] mm |

The small push predicted how the container would respond to a longer push after a reset. Adding the tray clip to the nudge improved the ordered model by just 0.03 mm [−0.38, +0.44]. Mean pooling did gain 1.27 mm [0.54, 2.05] from adding the tray. The experiment supports probing by fingertip for a first **scored** push. The separate tray interaction alone failed to improve selection over the shared policy.

The combined ordered model improved over shared in each prespecified family. Paired reductions were **7.78 mm** for boxes, **8.99 mm** for cylinders, **12.93 mm** for triangular prisms and **9.51 mm** for chamfered prisms (20 exteriors each). The reductions were 8.45 and 11.15 mm in the low- and high-friction builds. Generalization here covers new dimensions, fixed lateral loading and small starting-pose perturbations within these four simulated families. Weighted balls were excluded at project lock after an earlier action-family failure. [Family intervals and results for every selector](RESULTS.md) · [Population and earlier evidence](../../PROJECT_LOCK.md)

## Did frame order help?

With both clips, mean-pooled frame features reached **26.29 mm**, the ordered GRU **24.53 mm**, a GRU trained and evaluated with shuffled frames **25.11 mm**, and simple RGB tracking **24.72 mm**. The task-image-only model reached **37.48 mm**. The ordered model improved on mean pooling by **1.76 mm [0.92, 2.45]**. Its advantages over the shuffled GRU (**0.58 mm [−0.35, 1.25]**) and tracking (**0.19 mm [−0.57, 0.89]**) were unresolved. Pooling captured much of the benefit. The tracker, which uses displacement, extent and frame-to-frame speed, recovered nearly all of it. The contribution of chronology itself remains uncertain. [Full comparisons including single-clip controls](RESULTS.md)

![Paired reductions in executed placement error with 95% exterior-bootstrap intervals](paired-effects.png)

## What happened when the model watched the other load?

We kept the recipient's task image, goal, exterior, friction and task start fixed. The donor had the opposite ballast side and the same probe perturbation seeds. Exchanging the nudge alone in the combined ordered model added **23.09 mm [21.57, 24.57]**. Exchanging the tray alone changed error by **−0.03 mm [−0.17, 0.11]**. For each single-probe ordered model, exchanging its whole input changed error by +24.39 mm for the nudge and −0.04 mm for the tray.

Load-dependent settling left small differences even before motion, averaging 1.7% of first-frame pixels. First-frame-only controls scored 37.65 mm (nudge), 37.98 mm (tray) and 37.76 mm (both). As a descriptive check, reversing the load changed the visible center's net travel by a median 1.55 pixels during the nudge and 0.11 pixels during the tray translation. [RGB and reset audit](audit.json)

The replays show the input recording first, then both chosen pushes executed on the same recipient and reset. Pink marks the target. Examples use seed 31 and the changed decision nearest the median within each sign of the exchange effect.

| Probe | Correct recording helped | Correct recording hurt |
|---|---|---|
| Nudge (additional illustrations) | Changing the offset from −17 to +6 mm cut error from 39.53 to 8.37 mm at the same stroke and duration. [Watch](nudge-gain.gif) | The same offset change increased error from 14.58 to 24.69 mm. [Watch](nudge-failure.gif) |
| Tray (prespecified illustrations) | Correct 48.06 mm, exchanged 52.47 mm. [Watch](gain.gif) | Correct 31.71 mm, exchanged 24.79 mm. [Watch](failure.gif) |

## How the comparison was run

We trained on 160 fresh exterior groups, selected checkpoints on 40 validation groups, and tested frozen models on 80 disjoint groups. Each exterior crossed two ballast sides with two friction levels. Nudge, tray and placement each started from an independent reset. All policies shared the same 16 open-loop pushes and initial task views. Each RGB selector predicted the final error of each candidate from the 8-D probe code, task image, relative target and candidate motion, then executed the lowest-scoring motion. Single-probe encoders reused the two-branch input shape by duplicating the available clip. Shape, ballast and friction labels were restricted to simulation, scoring and controls. The shared policy selected the best training-set push per goal and beat the image-only policy on validation (36.84 versus 39.99 mm).

The locked score combines center displacement error with heading error expressed in millimeters. Cylinders score position only and boxes admit half-turn symmetry. Each selector made 2,560 decisions per training seed across four goals and two placement resets. Identical choices on the same start shared one deterministic execution, giving 8,555 distinct physical simulations. Intervals resample exteriors within family after averaging the paired decisions and seeds 31 and 67. Only the combined ordered comparison against the validation-selected no-probe baseline was primary. All earlier evaluation banks were development evidence. [Protocol](PROTOCOL.md) · [Validation selections](freeze.json) · [First-frame control selections](still-freeze.json)

## Reproduce the executed results

From the repository root, activate an environment with Python 3.9.13, NumPy 1.26.4, PyBullet 3.2.7, PyTorch 2.5.1, Pillow 11.0.0 and Matplotlib 3.9.4 (tested on CPU). Use a fresh output directory. The following commands use the published, hash-checked weights. A clean rerun reproduced both compressed logs and both numerical reports byte for byte.

```sh
export PUSH_ZERO_RUN="$PWD/handling_screen/data/reproduce-zero-shot"
cd handling_screen/zero_shot
python bank.py test
python model.py choose
python execute.py
python analyze.py
python replays.py
python audit.py
python figure.py
```

To retrain, use a separate fresh output directory and run `python bank.py train`, `python bank.py validation`, `python model.py fit`, and `python model.py fit-stills` before the test sequence above. To recompute the tables from the published logs alone, run `python analyze.py` from this directory with `PUSH_ZERO_RUN` unset. [Frozen weights](weights.zip) · [Chosen actions](decisions.csv.gz) · [Executed endpoints](executions.csv.gz) · [Numerical results](results.json) · [Replay cases](replays.json)
