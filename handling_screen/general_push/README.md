# Can two nudges help a robot place an unfamiliar object by pushing?

A robot sees an object on a table and a desired final position and heading. It chooses where on the exposed boundary to make contact, in which direction to move the fingertip, how far to travel and how quickly. The research question is whether watching a small interaction reveals a persistent property that changes this choice. The object has one fixed mass distribution throughout each run and the table has uniform friction. The experiment uses no special underside pads or moving ballast.

[Watch the mug](mug-push.gif) · [Watch the mustard bottle](mustard-push.gif) · [See decisions that helped and hurt](decision-outcomes.png) · [Inspect the drill and clamp in motion](tool-nudges.gif)

**Project judgment.** Learning from two nudges improved push selection on unfamiliar members of the household catalog, particularly with fixed uneven loading. Final observations captured most of the gain. On eight additional tool shapes the direct learned advantage nearly disappeared, even after correcting contact geometry. A defensible project asks when a visual dynamics representation transfers, with separate tests on compact containers and irregular tools. These data do not establish a universal material encoder or a real-robot placement improvement.

## What the real robot data say about contact

On MIT's square-on-plywood validation experiment, every push traveled 10 mm at 20 mm/s. We used 34,089 usable records at 11 contact locations and 31 approach angles on the same face. We chose commands for 18 short translation-and-turn goals on repeats 0–49 and scored them on repeats 50–99. Mean position-and-heading error was **5.46 mm** for a fixed central perpendicular push, **3.12 mm** when choosing contact location, **2.62 mm** when choosing approach angle and **1.67 mm** when choosing both. The metric converts heading error to chord displacement at a radius of 45 mm and combines it with translation.

Location explained 47% of the variance in final heading. Its interaction with approach angle explained another 26%, and repeat variability accounted for 21%. Approach angle alone explained 72% of the variance along the forward axis. Contact point and heading each influence a different part of placing this square. This experiment has one material pair and one shape. [Measured heatmaps](physical-grid.png) · [Results](physical.json) · [Yu, Bauza, Fazeli and Rodriguez, MIT Push Dataset](https://web.mit.edu/mcube/push-dataset/index.html)

## Learning to choose a push

We used five whole-family folds across 19 YCB scans spanning cans, boxes, bottles, drinking and pouring vessels, and tableware/cookware. Each scan had 24 simulated builds with size variation, a single friction coefficient and a fixed pressure distribution. Four had uniform supported mass. The other twenty had a smooth density gradient. The coefficients and loading are sampled simulation parameters. The scans supply geometry. [YCB models and attribution, Calli et al., CC BY 4.0](https://ycb-benchmarks.s3.amazonaws.com/index.html)

For each build, two brief nudges started from the same reference pose at different offsets on the same exposed side. Each provided 18 overhead RGB frames. The robot then selected a separate goal-directed push. The task has 18 goals combining 75 or 120 mm of forward progress, three lateral offsets and three target headings. Success requires **both** a final center within 20 mm and a final heading within 20°. We also score continuous pose error using a 50 mm angular lever arm. Every selector gets the same targets, camera calibration and action menu. The action-conditioned models receive the planned contact point and local geometry, direction, length and speed. No latent mass or friction enters the learned selector.

We trained on 81 crossed commands with two perturbed executions each. In the transfer test each held-out family had eight additional builds per shape and 48 continuously sampled commands inside the original ranges. Both builds and exact commands were new to that training fold. Each number is realized simulated success averaged equally over shapes, two fit seeds and both execution repeats. The oracle selected the action on the other repeat and achieved 71.7%. Percentages from the 81- and 48-action libraries have different reachability ceilings.

| RGB representation | Initial still | Final frames of both nudges | Mean pooled | Ordered GRU | Shuffled GRU |
|---|---:|---:|---:|---:|---:|
| Downsampled pixels and learned frame encoder | 42.7% | 46.7% | 47.3% | 45.8% | 45.7% |
| Spatial color moments and learned frame encoder | 42.3% | 51.5% | 51.4% | 50.0% | 47.4% |
| Image-tracked motion and learned frame encoder | 41.5% | 51.4% | 50.3% | 52.1% | 53.0% |

The color-moment encoder measures where each of 64 RGB bins lies in each frame and learns an eight-dimensional object code from push outcomes. The tracker uses an explicit body-color mask and gold heading mark. Mean pooling averages **frame embeddings within each nudge** and preserves which nudge was which. The shuffled GRU is trained and evaluated with frames individually permuted within each clip.

For the color-moment encoder, pooled video gained **9.1 percentage points** over the still image (paired shape bootstrap interval +4.5 to +13.9). The ordered GRU beat its own shuffled control by 2.6 points, but pooled video and final frames both did better than the ordered GRU. The tracker’s shuffled GRU also matched or exceeded its ordered version. A claim that temporal order is required would be premature. The direct pixel encoder's pooled gain was 4.6 points (−2.2 to +11.2). All intervals resample shapes with fixed learned weights. They describe this small catalog and omit training-set resampling. [Transfer figure](transfer-results.png) · [Tracked](conditioned-results.json) · [Pixels](pixel-conditioned.json) · [Color moments](color-moments.json)

Using only the first or second nudge gave 45.6% and 48.8% respectively with the tracker. Pooled evidence from both gave 50.3%. The gain over the second alone was 1.5 points (−0.5 to +3.9). For one fit seed, the pooled selector rescued 17.2% of goals that the still-image selector missed, and lost 8.5% that the still-image selector reached. The pictured decisions have the median difference in pose cost within each outcome group. [Execution examples and frequencies](decision-outcomes.png)

## What the nudges revealed

Holding the shell, total mass, goals, fingertip and perturbations fixed, we crossed two uniform table coefficients with two fixed loading profiles. Swapping the pooled tracker’s probe recordings between loadings **on the same surface** reduced success by 17.1 points (shape interval 10.3–23.8). Swapping recordings between surfaces **at the same loading** reduced it by 7.5 points (4.7–10.5). The feature supplied to the learner never names either property. These deliberately paired interventions isolate sources of information for the chosen parameter ranges.

At fixed surface, the loading change shifted the same commanded endpoint by 21.4 mm and 27.3° on average. At fixed loading, the surface change shifted it by 22.1 mm and 6.4°. On fresh builds with uniform density, still versus pooled tracker success was **59.8% versus 55.6%**. On builds with a fixed density gradient it was **35.3% versus 48.5%**. These exploratory subgroups have different difficulty. They explain why changing the loading mix changes the headline gain. Doubling total mass at fixed normalized loading changed neither position nor heading on the 456 integration-check pushes. Total mass scales inertia and the modeled support forces together. The learned quantity is an effective pushing response of object and surface. A pure material label would require independent evidence. [Four mug replays](matched-loading.png) · [Physical counterfactuals and integration checks](physics-checks.json) · [Paired learned selectors](conditioned-results.json) · [Loading subgroups](decision-outcomes.json)

## Transfer to eight new objects

We froze the original outcome-model training procedure, trained on all 19 shapes and added eight scans to the repository study. The initial convex hull crossed empty space on the drill and clamps. We therefore projected the part of each mesh below 25% of its height, retained holes and disconnected components, and queried the first contact reachable by a fingertip disk. The action selector received the corrected nominal contact. We kept pressure quadrature and load parameters fixed to isolate collision geometry. This remains a rigid planar model of the tools. Real table support, tipping, flex, jaw motion and compliance are unmeasured. The synthetic heading mark tracks an object reference point and can lie outside an irregular silhouette. [Inspect all eight boundaries and individual scores](new-objects.png) · [Actual drill and clamp replays](tool-nudges.gif)

On these corrected tools, pooled versus still success was **24.6% versus 23.7%** for spatial color moments, **25.3% versus 22.9%** for the tracker, and **22.7% versus 23.3%** for downsampled pixels. All three paired shape intervals included zero. The tracker helped the wood block, padlock and large clamp but hurt the wrench and spatula. The repeat-based best action reached 46.9%. The source shapes use the original convex model, so this test combines new objects with a contact-model change. Under the original convex approximation, pooled versus still tracker success was 22.6% versus 20.8%, also inconclusive. [Corrected results](section-results.json) · [Original convex geometry](convex-objects.png) · [Original results](extra-results.json)

As a separate check, a planner with the exact simulator and exterior compared the two RGB nudges with 27 hypothetical surface/loading combinations, then simulated the candidate goal pushes using the closest match. On the original catalog the prior-only planner reached 46.7% and matching the final probe frames reached 58.9%. On the corrected tool geometry the equivalent figures were **33.8% and 38.5%** (paired gain 4.7 points, shape interval +1.3 to +8.7). Matching the complete ordered clips also reached 38.5%. This establishes a simulation-based reference for the information in the observations under a known contact law. [Original catalog](identification.json) · [Corrected tools](section-id.json)

We also trained a visual encoder to estimate friction and two density slopes on the source objects, then passed its estimates to the same simulator planner. On the original family-out transfer check, pooled observations achieved **53.9%**, versus **40.3%** with its learned still-image encoder and **46.7%** with the fixed population prior. On the corrected tools, both learned still and pooled encoders reached **24.7%**, below the **33.8%** fixed prior. The probes improved friction estimation there, but estimates of the loading slopes got worse. Adding source simulation labels and an accurate decoder alone did not resolve extrapolation to tool shapes. [Hybrid selector and held-object parameter errors](hybrid-results.json)

Numerical checks on the original catalog reproduced all 456 sampled executions exactly. Doubling integration rate from 240 to 480 Hz changed position by 0.41 mm on average, then 0.20 mm from 480 to 960 Hz. On the corrected tools we checked 9,472 nominal and perturbed approach lanes, all with positive initial clearance, and replayed 256 executions exactly. A preliminary spatial query missed nearby edges for the finite-radius finger, so we discarded its scores and used an exact per-segment query. The corrected boundary figure shows the geometry actually scored. Adding four approach sides in the earlier convex diagnostic changed the repeat-based best achievable rate from 40.4% with 48 one-sided commands to 40.6% with all 192. An equal-size, balanced 48-command menu achieved 12.7% for these predominantly forward goals. [Integration](physics-checks.json) · [Corrected contact checks](section-checks.json) · [Convex side-menu diagnostic](reachability.json)

These are exploratory measurements. Family-out results use disjoint shapes for each fitted model. The eight-tool geometry repair and follow-up diagnostics were motivated by inspection of the original transfer results. A confirmatory real-object experiment needs a separate object set.

## One push versus a correction

The initial direct image model predicted the endpoints of 81 independent action IDs. It had difficulty on new families. The goal-only selector achieved 20.2%, direct-pixel still models 14.9–16.1%, pooled models 19.6%, and ordered models 17.9–20.5%. Sharing one predictor across actions in physical coordinates improved transfer on that same library. Choosing on the opposite repeat gave 49.0% with all controls available, 40.7% with contact fixed at center, 26.5% with approach fixed at normal, 23.1% with stroke fixed at the middle length and 37.6% with speed fixed at the middle speed. Each restricted menu contained 27 actions. These comparisons depend on the tested ranges and goal set. [Direct model, restricted menus and position-only scores](general-results.json)

In a second experiment the first push itself moved toward the goal. After settling, the robot could stop or select one of 36 corrections from four approach sides. A population model choosing its second command in advance achieved **16.4%**. The same model using the observed pose achieved **33.4%**. A geometry-aware pose-feedback controller achieved **35.8%**. Adding the ordered first-push video to the latter gave **35.3%**. The final pose is supplied equally to feedback policies. The simulator restarts the settled body at that pose for each alternative and assumes free fingertip repositioning. Separate resettable nudges carry an additional interaction cost in the one-push experiment. [Two-push feedback results](feedback-geometry.json) · [Initial two-push models](correct-results.json)

## Physical image check

CMU's public Sawyer archive contains 7,502 before/after image pairs on eight colored blocks in clutter. We obtained 7,208 usable target tracks and 2,150 held-out queries from the final 30% of numeric IDs. We inferred the contacted block from the initial frame and supplied fingertip path. Among tracked targets moving over four pixels, 92.3% were also the largest observed mover. The automatic labels can be wrong, especially in clutter. A visual review included one before/after example of each color.

A population model trained without the query block reduced displacement error from 18.93 pixels for zero motion to 9.92 pixels. With a common six-block prior, 2, 8 and 32 prior interactions with the correct block changed mean error by **+0.29, +0.43 and +0.17 pixels**. The corresponding wrong-block changes were +0.34, +0.56 and +0.36. This simple residual calibration failed to improve prediction. The release provides before/after pairs and one observed action per scene, so this study measures displacement forecasting. Real-world gains in action selection remain unverified. [Physical RGB results](real-rgb.json) · [Ye et al., CMU Pushing Dataset](https://github.com/CMURobotAndVisualLearningLab/Pushing-Dataset)

## Reproduction

Run locally from the repository root. The tested environment used Python 3.9, NumPy 1.26.4, PyTorch 2.5.1, Pymunk 6.9.0, Pillow 11.0.0, SciPy 1.13.1 and Matplotlib 3.9.4. No Oscar allocation was used. Raw public archives and rollout banks are cached under the ignored `handling_screen/data` directory. The three physical archives and all 27 scan archives have checksum verification. Model seeds are 31 and 67. The physical and simulated experiments share no training data. [Experiment sequence and decisions](PLAN.md)

```sh
python handling_screen/container_push/assets.py --download
cd handling_screen/general_push
python download.py
python measured.py
python real_rgb.py
python bench.py
python corrections.py
python evaluation.py general
python evaluation.py correct
python transfer_bank.py
python crossed.py
python conditioned.py
python feedback_geometry.py
python pixel_conditioned.py
python pixel_conditioned.py --moments
python physics_checks.py
python new_shapes.py assets
python new_shapes.py collect
python new_shapes.py evaluate
python reachability.py
python identify.py
python outlines.py
python outline_checks.py
python new_shapes.py outline
python identify.py --outline
python hybrid.py encode
python hybrid.py execute
python hybrid.py report
python figures.py
python decision_outcomes.py
python catalog_figure.py
python outline_movie.py
python loading_figure.py
```
