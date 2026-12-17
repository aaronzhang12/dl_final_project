# How much of the towel opened after each fling?

Oscar completed all 128 training flings. The best single movement used three quarters of the published swing speed. After the towel settled, it covered **63.85%** of the area it would cover laid flat, compared with **59.66%** for the published FlingBot controller. None of the 128 flings reached the 85% goal. The largest result was 78.21%.

## Where the robot picked up the towel

On the first starting fold, FlingBot chose points diagonally across the visible towel on all eight materials. On the second, it chose two points near the right end on all eight. Both grippers held the towel at the same time during every execution. The choice of points still mattered to the comparison because it determined how the robot began its lift. [See the two pickup points on all 16 starting images](training-pickups.png)

Every method used the same saved towel, opening image and intended pickup points for a given material and fold. We repeated each method twice. On each repeat we applied the same small displacement to the pickup points for all four methods, up to 2 mm per hand. The three fixed movements also shared a 55 cm lift and the same spread rule. They spread the hands to 1.79 times their starting separation, capped at 70 cm. The published controller adjusted the lift and spread during each attempt.

| What the robot did | First starting fold, diagonal pickup | Second starting fold, pickup near the right end | Average over both folds |
| --- | ---: | ---: | ---: |
| Before the robot moved | 62.46% | 68.39% | 65.42% |
| Used the published FlingBot controller | 51.54% | 67.78% | 59.66% |
| Used the fixed lift and spread at 75% of the published swing speed | 56.38% | 71.32% | **63.85%** |
| Used the fixed lift and spread at 100% of the published swing speed | 53.76% | 71.54% | 62.65% |
| Used the fixed lift and spread at 125% of the published swing speed | 50.55% | 62.22% | 56.39% |

Each method has 16 executions per starting fold. At three quarters speed, the robot opened more towel than it started with in 11 of its 32 executions. Across 16 saved starts, the median absolute difference between the two attempts was 2.14 percentage points for this movement and 9.53 points for the published controller. The 4.19-point average difference between these methods includes both the change in swing speed and the change in how the robot lifts and spreads its hands.

## Did knowing the pickup locations help choose the speed?

We set one training material aside, chose the speed from the other seven, and looked up what actually happened at that speed on the material set aside. We repeated this for all eight materials. Choosing one speed for both pickup patterns gave **63.85%** coverage. Choosing a speed separately for the diagonal and same-end pickups gave **63.81%**. The latter rule kept three quarters speed for every diagonal pickup. It used the published speed for seven of the eight same-end pickups and three quarters speed for the eighth.

Choosing by starting fold gave exactly the same choices as choosing by pickup pattern. Each fold always came with its own pickup pattern. The second fold also began with more towel area showing. These runs leave open how much of the difference between folds came from the pickup itself. The common lift and spread were calibrated using all eight training materials. Testing a frozen rule on fresh towels and testing a model that watches a short lift are separate experiments.

## Watch one comparison from the same start

Follow the first material on its first starting fold. The towel began at 62.46% coverage. All four executions used the same diagonal pickup. In the recording the towel narrows between the hands before the swing. At three quarters speed it landed with more of its left side spread across the table and covered 57.42%. At the published speed with the same fixed lift and spread it covered 54.21%. At one and a quarter times speed it covered 48.58%. The published controller landed at 44.49%. Even the best of these four results covered less area than the towel did before pickup. The orange line marks the same 85% goal throughout. [Watch all four executions together](matched-training-flings.gif) · [Open the four final camera images](matched-training-flings.png)

## Making pickup location part of the motion template

The new template places the two pickup points relative to the towel outline in its opening picture. One hand stays 15% of the way in from a short edge. The other can grasp at that same depth or move farther down the towel to 65%. Both alternatives land on visible cloth in all 16 training images. These are proposed targets. The robot has yet to execute them. A direct test would try both pairs on the same saved start, using the same swing speed, lift height, final hand spacing, release and repeated placement errors. It would tell us how much changing that one pickup point changes the final area. [See both proposed pickups on each starting fold](proposed-pickup-locations.png) · [Read how the pickup locations are defined](../../PICKUP.md)

Oscar job 10016976 completed 126 new executions in 13 minutes 7 seconds on a GeForce RTX 3090. The two earlier executions came from job 9974447. We matched all 128 planned executions to their measurements, verified their recorded opening images, checked matched starts and grasp offsets, and recomputed coverage from the saved areas. The selected speed agrees with the choice saved on Oscar. The raw recordings and attempt records are under `~/scratch/adafold-reproduction-v1/towel-unfolding-v1/output/`. [All measurements by material, fold, speed and repeat](results.json) · [Experiment design](../../README.md)
