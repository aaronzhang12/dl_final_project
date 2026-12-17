# Where to pick up a partly folded towel

Oscar job 10235155. One training towel, two saved folds, four matched executions per setting. The first job, 10233956, stopped before simulation because the container image was missing. The replacement used the restored image with the original checksum.

## How we isolated the pickup

We restored the same particle positions, velocities and camera image before every execution on a given fold. In each repetition, every pickup received the same small offsets, up to 2 mm per hand. The original controller chose one pair of points from the opening image. For the other six pairs we measured left, center and right at 20%, 50% and 80% of the visible towel width. Both hands had the same nominal horizontal image coordinate. A narrow pair spanned 30% of the visible height, and a wide pair spanned 70%. The hands grabbed whatever layers the simulator put at those points.

All seven pickups used the original lift targets and the same 75% swing on a given start and repetition. The hands lifted to 55 cm and spread to the same distance as the original 75% swing for that repetition. This controlled an important confound because the old template normally sets its hand spacing in proportion to the distance between the two pickup points.

Coverage is the area of the table covered by the towel, expressed as a percentage of the area of that towel lying flat. We measured the start before pickup and the finish after release and 120 settling steps. The target was 85%. A change from 60% to 65% is a gain of 5 percentage points.

## Pickup results at 75% speed

| Pickup | Fold 1 final (change) | Fold 2 final (change) |
|---|---:|---:|
| FlingBot pair | 56.9% (-5.5 points) | 69.1% (+0.7 points) |
| Left, narrow | 54.0% (-8.5 points) | 57.6% (-10.7 points) |
| Left, wide | 80.5% (+18.1 points) | 76.0% (+7.7 points) |
| Center, narrow | 60.9% (-1.6 points) | 49.9% (-18.4 points) |
| Center, wide | 72.9% (+10.5 points) | 42.6% (-25.7 points) |
| Right, narrow | 69.0% (+6.6 points) | 76.4% (+8.0 points) |
| Right, wide | 86.5% (+24.0 points) | 78.6% (+10.2 points) |

Each figure shows the first matched execution at every pickup. The table averages all four. The photos are rendered simulator images. The front camera captured the exact instant before the forward swing. Photographs in each row share a single crop and scale.

## Does the best motion change with the pickup?

We tested four swings on three pickups chosen in advance. We crossed 75% and 100% of FlingBot’s swing speed with two forward endpoints, +20 cm and +8 cm, measured from the simulator origin. The shorter swing moved forward 12 cm less. The lifting and lowering sequence and release stayed the same. These comparisons reused the 75% standard-reach executions from the first experiment.

| Fold and pickup | 75%, standard | 100%, standard | 75%, shorter | 100%, shorter |
|---|---:|---:|---:|---:|
| 1, FlingBot pair | 56.9% | 53.7% | 60.3% | 56.2% |
| 1, Left, wide | 80.5% | 77.1% | 79.7% | 69.6% |
| 1, Right, wide | 86.5% | 91.3% | 80.1% | 85.3% |
| 2, FlingBot pair | 69.1% | 67.8% | 67.1% | 67.0% |
| 2, Left, wide | 76.0% | 74.9% | 74.3% | 73.2% |
| 2, Right, wide | 78.6% | 78.2% | 76.8% | 75.2% |

We chose motions using repetitions 1–2 on both folds. We then measured performance using repetitions 3–4 on those same saved folds. Giving each of the three pickups equal weight, the best shared motion on the first two repetitions was 75% speed, standard reach. It averaged 74.8% on the last two. Choosing a motion separately for each pickup averaged 75.9%, a difference of +1.0 points. The project’s practical gain threshold is 5 points.

The choices made using the first two repetitions were FlingBot pair → 75% speed, shorter reach, Left, wide → 75% speed, standard reach, Right, wide → 100% speed, standard reach.

If the robot can also choose the pickup, a stronger baseline is to freeze both decisions. Among the three pickups with all four swings, the first two repetitions selected Right, wide with 100% speed, standard reach. That single combination averaged 85.3% on the remaining repetitions. Across all seven pickups at 75% speed, the first two repetitions selected Right, wide, which averaged 82.9% on the remaining two.

If we also use the fold identity when choosing the swing, the six pickup-and-fold combinations average 76.3% on repetitions 3–4. The swing with the highest average on repetitions 1–2 still had the highest average on repetitions 3–4 for 6 of the 6 combinations. With only two repeats in each comparison, a small change of rank is weak evidence.

Both hands were holding a simulated cloth particle immediately before the swing in 128 of 128 executions. Across all settings 11 of 128 reached 85% coverage. These totals describe the tested settings and their deliberate repetition.

This tests repeatability on two folds of one training towel. Pickup identity was known in advance. A rule that uses that identity requires no probe video. An improvement from watching the towel move would require a direct comparison on new towels of the same scorer with and without the correct video.
