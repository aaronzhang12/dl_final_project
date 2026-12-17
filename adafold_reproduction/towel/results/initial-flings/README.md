# What happened when FlingBot swung the first towel?

FlingBot picked up the towel with both grippers and swung it from two different starting folds. The towel covered less of the table after both flings. We measured the area covered after release and 120 settling steps, then divided by the area of the same towel laid flat. We had set 85% as the goal before either execution.

| Starting fold on the same towel | Before the lift | After settling | Change in coverage | Height at the start of the swing |
| --- | ---: | ---: | ---: | ---: |
| 1 | 62.5% | 44.5% | −18.0 percentage points | 35 cm |
| 2 | 68.4% | 61.2% | −7.1 percentage points | 60 cm |

The overhead images show the same camera crop throughout. The white dots are the grippers. Every orange line marks the same 85% goal. Each row follows a single execution. [Watch both flings](two-flings.gif)

![Actual overhead images before lifting, while held, during the swing and after settling for each starting fold.](two-flings.png)

**Follow the first row.** The towel began as a rectangle with one flap folded over. The robot lifted it and spread its hands until they were 1.65 times their starting distance apart. From above, the suspended cloth looked like a narrow strip between the white grippers. During the swing the free edge spread outward. After release the towel settled into a roughly triangular shape with a corner folded back over the middle. It covered 0.117 square metres of table. The same towel laid flat covered 0.263 square metres, which gives the reported 44.5%.

In the second row, more of the towel spread out during the swing. A flap still lay over the towel after it settled. Both runs used the published controller at its usual swing speed. The starting folds and grasp points differed, and each ran once. These measurements establish that we can execute, record and score the movement. Measuring the effect of changing swing speed requires trying different speeds from the same saved start. Testing whether a lift video helps the robot choose requires comparing the same decision model with and without that video.

Oscar job 9974419 verified the installation and loaded the released weights in 27 seconds. GPU job 9974447 ran both executions in 50 seconds using a Quadro RTX 6000 and source revision `f55cedf1619459cc85f4e03aa3e8308a2bb65ac2`. We verified the opening images against the saved image hashes and recomputed each final percentage from its recorded areas. The full frame archives, starting states, selected grasps and attempt records are under `~/scratch/adafold-reproduction-v1/towel-unfolding-v1/output/` on Oscar. [First execution measurements](cloth00-pose0-repeat0-published.json) · [Second execution measurements](cloth00-pose1-repeat0-published.json) · [Experiment design](../../README.md)
