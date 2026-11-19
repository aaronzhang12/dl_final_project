# Can a robot choose a better push for an unfamiliar container?

A robot nudges an object, watches a second interaction, and chooses one fingertip trajectory to park it at a requested position and heading. The experiments distinguish a persistent hidden property from the object's transient state. An insert's shape, sliding friction and mount stay fixed. Its starting position and angle can differ between the probe and the scored push. An empty container can also have a persistent property, such as which part of the base has the most grip.

[Watch the same empty cup turn in opposite directions](empty-cup.gif) · [Watch the mug probes and two chosen pushes](mug.gif) · [See the four inserts move inside the pitcher](contents.gif) · [See all 19 scanned objects](scanned-containers.png)

![Two empty cups given the same center push with opposite grip patterns on their undersides](empty-cup.png)

The example uses a centered 110 mm stroke in 0.36 s. Switching the pads on the same empty cup changes its heading from +39° to −49° and its lateral displacement from +19 to −16 mm. Both runs have the same reset and an average friction coefficient of 0.36. The underside diagram and trajectory overlay are for review. [Measured endpoints](cup-example.json)

## What the original probe learned

The original PyBullet model stayed frozen. We supplied it with a recording of the correct object, a visually identical object with different friction, or one with the opposite ballast. The selected action always ran on the correct object. Each comparison used 120 objects in 30 matched sets, common probe resets within each set, four goals and two fresh execution resets.

| Friction intervention | Correct clip | Swapped friction | Swapped ballast |
|---|---:|---:|---:|
| Original object coefficient, affecting both interfaces | 30.4% | 24.2% | 6.0% |
| Only object–table friction varies, fingertip coefficient fixed | 31.4% | 21.1% | 5.2% |
| Only object–finger friction varies, table coefficient fixed | 37.9% | 33.5% | 6.0% |

The entries are actual parking success. With only table friction varying, the wrong friction increased pose cost by 6.1 mm (paired exterior bootstrap 95% interval 3.5–9.2 mm). The wrong ballast increased it by 23.8 mm (19.2–28.2). Corresponding finger-only penalties were 2.3 and 25.2 mm. These quantify the selector's dependence on each observation under the tested ranges. They do not partition outcome variance. [Original](old-twins.json) · [Table only](old-table-twins.json) · [Finger only](old-finger-twins.json)

## Everyday containers with and without contents

We used real scanned exteriors from the YCB dataset. The overhead images use scan height for shading. For low tabletop pushes, the planar simulator uses a convex hull of the scan between 12% and 25% of its height. Scan geometry is measured. Shell mass, floor and interior properties are simulated interventions. Four frictional supports contact the table. A hidden carrier can contain a disk or an oblong slider. A fixed exterior mark makes label heading visible, even for a round can. Loose inserts are reset independently before each probe and push. Different materials and candidate actions share reset seeds so changes are attributable to the intervention. [YCB data and object credits](https://ycb-benchmarks.s3.amazonaws.com/index.html) · [Archive hashes and contact outlines](shapes.json)

The front approach ray first intersects the visible contact hull. The robot chooses normalized lateral offset, approach angle (within ±20°), stroke (78–158 mm) and duration (0.19–0.62 s). Probe images are 64 × 64 RGB, 21 frames per clip. The camera sees the exterior and external fingertip or moving board. Neural models use reduced RGB or explicitly identified RGB tracks. The original 24-action menu is shared across all selectors and 18 independently crossed position and orientation goals. Parking requires center error ≤20 mm and heading error ≤20°. Pose cost in millimeters combines center error and the chord displacement of a point 50 mm from the center in quadrature. Goals enter after training the outcome model.

| Screen on held-out scans | Goal-specific common push | Initial still | Pooled features | Ordered GRU |
|---|---:|---:|---:|---:|
| Mug, mustard bottle, pitcher. Vary table friction, support radius, contents | 39.8 | 35.9–37.0 | 33.7–34.3 | 33.9 |
| Tuna can, pudding box, spray bottle. Fix both frictions and use nudge + jog | 27.1 | 26.8–27.3 | 26.4–27.0 | 27.2–27.6 |
| Cup, plate, skillet. Empty, equal mean friction, varying pad layout | 28.3 | 28.3–28.4 | 28.7–29.4 | 28.3–31.6 |

Lower pose cost is better. Ranges span two training seeds. Each row evaluates a different cohort. In the first screen, 24 source builds trained the model. Sixteen further builds of familiar shapes and six builds of the three new shapes were kept separate. Every build crossed two table frictions, two support radii and six content types. The bonded mass and the four sliding inserts have identical loaded mass. A model given only the first and last frame achieved 33.6–34.5 mm on the new shapes. Four chronological bins improved over pooling by 0.27 and 0.05 mm across seeds. Swapping only table friction added 7.5–8.1 mm to ordered selection cost. Swapping only insert lining added 0.30–0.34 mm, and swapping disk for bar changed cost by about 0.01 mm. [Selectors, uncertainty, readouts and swaps](results.json)

The second screen held table friction at 0.36 and lining friction at 0.16. We crossed two effective normal contact stiffnesses with empty, bonded, free disk, free bar and four centered spring/damper mounts. A restrained disk has stable stiffness and damping and can move during the push. A second pair of clips replaced the position-controlled nudge with a freely moving 115 g striker. Neither probe pair gave a consistent temporal benefit. As a diagnostic, using the other execution to choose a push for each exterior gave 24.83 mm. Allowing that diagnostic to distinguish every hidden setting gave 24.14 mm. Mount stiffness changed an individual push endpoint by 5.8 mm on average, yet knowing it improved push selection by only 0.28 mm within matched pairs. This measures the tested menu and goal distribution. [All models and probe pairs](fixed-results.json) · [Conditional choice and physical twin effects](headroom.json)

## Empty objects and reusable representations

For the third screen, the four equal-load supports have a fixed average coefficient of 0.36. Only the direction and magnitude of the material gradient across the base vary within a matched build. We used uniform pads and eight directions. Evaluation directions lie halfway between the source directions, with small continuous jitter. A center of mass shift cannot explain this experiment. The camera framing enlarges to include large items such as the skillet.

On new builds of the 14 familiar shapes, pooling reached 34.1–34.2% success and the ordered model 32.8–33.3%, against 26.9–27.3% from stills. The cup, plate and skillet were excluded from training. On these three the common push reached 35.0% and the ordered selector 26.3–33.1%. The opposite-repeat diagnostic rose from 38.0% with exterior alone to 53.1% when allowed to distinguish layouts on those same shapes. Knowing the layout has practical value. The direct selector did not reliably extract that value on new shapes. All single-probe, endpoint, phase, local-frame and shuffled controls are recorded. [Empty-object results](pad-results.json)

We also pretrained a code to match a physical setting across independent probe resets among nine visually identical alternatives. It received no push outcomes during pretraining. We froze it and trained a separate predictor from the first RGB still, the code and continuous action parameters. On 32 new pushes and eight new goals, the ordered code reached 42.2–48.3% on fresh builds of familiar shapes, versus 34.4–35.5% for the still. On completely new shapes, ordered reached 40.9–41.6%, pooled 28.2–33.6%, and shuffled 24.5–32.4%. The still reached 49.0–51.0%. Order helped this code transfer relative to both video controls, while the still remained the better robot controller there. [New commands, goals and independent probe pretraining](pad-transfer.json)

## When the robot has a model of the item

A separate diagnostic gives every method the same nominal catalog geometry, centered shell mass of 0.2 kg and nine candidate pad maps. The simulated reference bank uses the unscaled scan, an assumed grip contrast of 0.65 and independent reset seeds. The target objects vary in scale, shell mass, grip contrast and grip direction. A probe chooses a reference map. The planner ranks the 32 pushes under that map's predicted outcomes. The blind planner integrates predicted costs across maps. No parking outcomes from the target build are available for selection. This comparison assumes the correct catalog identity, accurate contact mechanics and simulated reference videos.

On the three unseen empty-object scans, ignoring the probe reached 55.2%, matching mean pixel changes reached 64.6%, matching the endpoints reached 65.4%, and matching corresponding video frames reached 68.1%. Giving the planner the nearest true gradient reached 75.2%. The original learned ordered codes produced 54.3% and 58.6%. Simple visual matching was competitive. [Catalog comparison and per-object outcomes](catalog.json)


### Closing check on two untouched scans

A second stacking cup and a skillet lid were reserved before the closing comparison. Each contributes four new builds, nine pad layouts, eight goals and two execution repeats. Every controller sees the same catalog and action menu. The order-free set control solves the exact minimum-cost one-to-one matching of the 21 frames within each probe. It keeps every observation and can choose its own time alignment. The learned matchers extract the silhouette centroid and heading mark from RGB, then fit a shared frame encoder or GRU to match observed and nominal layouts on the 14 source scans. No parking outcomes enter this matching objective. These models use an engineered visual front end.

| Catalog planner on the closing pair | Cup success | Lid success | Overall success | Pose cost, mm |
|---|---:|---:|---:|---:|
| Ignore the probe | 15.3% | 70.1% | 42.7% | 29.51 |
| Match raw RGB as an unordered set | 21.4% | 66.7% | 44.0% | 28.68 |
| Match raw RGB in chronological order | 21.4% | 65.3% | 43.3% | 28.75 |
| Learned pooled track features | 19.4–19.6% | 74.5–75.3% | 47.0–47.5% | 26.97–26.98 |
| Learned chronological phase bins | 21.2% | 74.7–75.2% | 47.9–48.2% | 26.90–26.93 |
| Learned GRU | 19.8–22.9% | 74.8–76.4% | 48.1–48.9% | 27.12–27.71 |
| Same GRU, shuffled independently | 20.7–22.9% | 74.8–75.0% | 47.8–48.9% | 26.86–27.11 |
| Nearest true pad map | 27.6% | 84.7% | 56.2% | 23.26 |

On two additional execution resets at double the simulation rate, the blind planner reached 41.5%, learned pooling 47.4–47.7%, and the GRU 49.3–49.4%. The raw unordered set achieved 45.4% versus 44.7% for chronological pixel matching.

The learned material matcher improves on the blind catalog planner on both objects. Shuffling the frames leaves robot performance close to the chronological GRU. The raw chronological advantage on the earlier three shapes did not repeat here. The small cup remains difficult under every method. The effective sample of geometries is two, regardless of how many candidate actions we simulated. [All closing results and paired differences](order-check.json)

## Scope and reproducibility

The simulated contact law omits tipping, sliding across curved floors, out-of-plane shell deformation and detailed handle contact. Each shell's rotational inertia uses a uniform contact hull. The effective fingertip compliance is a normal spring-damper contact approximation. The scan does not tell us how a real empty bottle is weighted, what its underside is made of, or what it contains. The friction gradient is an explicit, testable intervention a physical experiment could implement with interchangeable pads. Shared simulator equations favor the catalog approach. It needs physical calibration before its numerical gains can be treated as robot evidence.

A replay audit exactly reproduced the recorded endpoints of 396 mixed-friction and 144 fixed-friction cases. Doubling the step rate moved the center by a median 0.55 mm and 0.48 mm respectively. The largest differences were 4.92 and 9.14 mm. One mixed-friction case changed heading by 24.6°. No audited insert center escaped its carrier. Soft-contact indentation reached 10.3 mm in the fixed-friction audit. Submillimeter model differences should be interpreted accordingly. The code records models from both seeds, condition-specific readouts, negative controls and failed scientific comparisons. [Numerical audit and mug example](audit.json) · [Experiment sequence](PLAN.md)

Run locally from this directory with the parent [requirements](../requirements.txt) plus SciPy 1.13.1 for exact frame assignment. The runs used CPU. Public archives, regenerated clips, command outcomes and choices live in the ignored directory `handling_screen/data/container-push/`. `assets.py --download` verifies the archive checksums. The historical frozen PyBullet check also uses the local `motion_v2/parking-transfer.npz` and `motion_v2/push-forward.pt`; the [original pushing report](../motion_v2/README.md) documents that pipeline.

```sh
python assets.py --download
python old_twins.py
python old_twins.py --interface table
python old_twins.py --interface finger
python collect.py
python learn.py
python fixed_bank.py
python fixed_learn.py
python headroom.py
python pads.py
python pad_learn.py
python pad_transfer.py
python catalog.py
python order_check.py
python review.py
python pad_review.py
python contents_view.py
```
