# How much tabletop pushing practice does one nudge save?

**One 0.60 s nudge reduced first-placement error by 10.29 mm against the target-aware shared action and by 12.68 mm against the image-only controller.** With two practice pushes, the nudge controller reached the five-push image controller's accuracy within the prespecified 2 mm margin. Against the stronger five-push shared controller, the first budget that met the same criterion was five. The test included 640 loaded container builds nested in 160 previously unseen simulated exteriors.

| Controller | Probe time per object | 0 practice | 2 practice | 5 practice |
|---|---:|---:|---:|---:|
| Shared action per goal, adapted with practice | 0 s | 35.91 mm | 27.43 mm | **23.03 mm** |
| Initial task image | 0 s | 38.30 mm | 29.26 mm | 24.36 mm |
| Nudge video and task image | 0.60 s | 25.61 mm | 25.01 mm | 23.45 mm |
| Nudge and tray videos plus task image (secondary) | 1.20 s | 25.04 mm | 24.90 mm | 23.54 mm |

![Executed placement error in millimeters versus zero, two and five practice pushes, with separate curves for the two no-probe and two probe controllers](practice-curves.png)

The points are means of executed final pose error. The bars are pointwise 95% intervals across exteriors. Lines connect the three measured budgets. Comparisons below use paired intervals adjusted simultaneously across all 12 predeclared contrasts. Positive differences mean lower error for the nudge controller.

## Did practice close the gap?

| Paired reduction in executed error, mm [simultaneous 95% interval] | Against shared | Against initial image |
|---|---:|---:|
| First push, both at 0 practice | +10.29 [8.55, 12.04] | +12.68 [11.81, 13.56] |
| Both at 2 practice | +2.41 [1.66, 3.17] | +4.24 [3.62, 4.86] |
| Both at 5 practice | −0.42 [−0.82, −0.01] | +0.91 [0.48, 1.35] |
| Reduction in the first-push gap after 5 practice | +10.71 [8.94, 12.48] | +11.77 [10.88, 12.67] |
| No-probe at 5 minus nudge at 0 | −2.58 [−3.44, −1.73] | −1.25 [−2.08, −0.43] |
| No-probe at 5 minus nudge at 2 | −1.98 [−2.75, −1.21] | −0.65 [−1.40, 0.09] |

After five shared practice pushes, both equal-budget gaps lay entirely within ±2 mm. The adapted shared controller was slightly more accurate than the nudge controller. For the cross-budget claim, nudge plus two averaged **0.65 mm worse** than image plus five, with an interval from 0.09 mm better to 1.40 mm worse. Nudge plus zero narrowly missed the 2 mm criterion against image plus five. Against shared plus five, nudge plus two could be as much as **2.75 mm worse**. Two is therefore the smallest measured qualifying budget against the image baseline, and five is the smallest against both. Budgets of one, three and four were unmeasured.

The nudge is itself a small fingertip push. Nudge plus two uses **three physical interactions before the scored push**. Image plus five uses five. The two- and five-push practice sequences take 1.78 and 4.35 s of nominal motion and hold time, respectively, shared by every controller. The probe times in the table are additional and exclude repositioning and reset overhead. These are simulator script durations.

## Where was the gain?

Paired reductions against the shared controller, in mm. Family and friction breakdowns are descriptive.

| Practice | Box | Cylinder | Triangular prism | Chamfered prism | Low friction | High friction |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 9.40 | 8.45 | 12.60 | 10.73 | 8.11 | 12.48 |
| 2 | 1.27 | 1.28 | 3.61 | 3.49 | 0.61 | 4.22 |
| 5 | −1.72 | 0.29 | 0.41 | −0.65 | −0.14 | −0.70 |

## What did each controller learn from practice?

The simulator, probe script, action menu, requested relative poses and final pose-error metric come directly from the project lock. The primary probe was the off-center fingertip nudge, selected from the prior zero-shot study. Its validation-frozen encoder produces an eight-dimensional vector. Both probe controllers also see the same initial task image as the image-only model. The shared controller starts from the source mean error for each goal/action pair. Every method uses the same four-coefficient addition to its scalar scorer. All RGB encoders and original network weights stay frozen. [Project lock](../../PROJECT_LOCK.md) · [Earlier zero-shot study](../zero_shot/README.md)

The adapter's four directions are principal components of differences among source objects' measured error tables. Each direction assigns a value to each goal and candidate action. For each new object we fit four coefficients by ridge regression on its observed practice errors minus that controller's original predictions. The common penalty was 52.46 mm², estimated from repeated source executions. After two and five practice pushes, the winning action changed on **29.7% and 43.3%** of nudge decisions, **65.1% and 73.6%** of image decisions, and **61.5% and 82.6%** of shared decisions relative to zero practice.

We selected the fixed sequence for its information about those four directions using the original 160 training exteriors. Each push supplies just one scalar error against its assigned goal. The first two rows are the complete two-push condition. Every method and query goal on that build shares the same prefix.

| Practice push | Requested forward / lateral / yaw | Fingertip offset | Stroke | Duration |
|---:|---|---:|---:|---:|
| 1 | 90 mm / −20 mm / −30° | +6 mm | 132 mm | 0.34 s |
| 2 | 90 mm / +20 mm / +30° | −6 mm | 108 mm | 0.54 s |
| 3 | 125 mm / −20 mm / −30° | −6 mm | 132 mm | 0.54 s |
| 4 | 125 mm / +20 mm / +30° | −17 mm | 132 mm | 0.34 s |
| 5 | 90 mm / +20 mm / +30° | −6 mm | 132 mm | 0.34 s |

The design and comparisons were committed before collecting confirmation observations (`4c428fa`). Each probe, practice trial and scored start used a separate perturbation seed. The two scored starts were matched across controllers and budgets. Each controller selected one of 16 pushes for each of the four goals before any scored push was executed. Across 3,200 practice pushes and 5,120 decisions per selector and training seed, there were 14,780 distinct scored executions after sharing identical choices on identical starts. Intervals resample exteriors within the four prespecified families and average seeds 31 and 67. [Protocol](PROTOCOL.md) · [Frozen source design](design.json) · [All results](results.json)

## Reproduction

Use the [zero-shot CPU environment](../zero_shot/README.md#reproduce-the-executed-results) and start at the repository root. The saved design and six hash-checked checkpoints allow a fresh evaluation without retraining. The independent rerun reproduced the numerical results. We also replayed 160 practice labels and 320 scored endpoints, checked all nine reset seeds per exterior, and inspected rendered examples from each family.

```sh
export PUSH_FEW_RUN="$PWD/handling_screen/data/reproduce-few-shot"
python handling_screen/few_shot/study.py observe
python handling_screen/few_shot/study.py choose
python handling_screen/few_shot/study.py execute
python handling_screen/few_shot/report.py
```

To regenerate the source design, run `study.py design` before these steps. It reads the original training bank under `handling_screen/data/zero-shot-v1/train`. Set `PUSH_FEW_SOURCE` to point to a regenerated source bank. To regenerate the summary and plot directly from the published logs, run `report.py` with `PUSH_FEW_RUN` unset. [Common practice errors](practice.csv.gz) · [Frozen query choices](choices.csv.gz) · [Executed query endpoints](executions.csv.gz)

**Proposed title:** *One Nudge Before the Push: Probe-Conditioned Placement of Unfamiliar Loaded Containers*

**Strongest claim.** On new flat-bottomed containers from four simulated shape families, one standardized nudge substantially improved first-push placement. It reduced the measured practice budget from five to two for reaching image-only accuracy within 2 mm. Five practice pushes closed the gap with a strong source-derived controller that received no probe video.
