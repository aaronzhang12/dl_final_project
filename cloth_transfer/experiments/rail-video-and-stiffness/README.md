# Choosing a release from a rail-draping demonstration

Jaron's first learned pilot asks whether the source demonstration and both materials' bending coefficients help choose an action for a new cloth. The choices are release offsets of 0.070, 0.105, 0.140, and 0.175 beyond the fixed rail. The existing pickup and motion script executes the selected release. Stretch, mass, and shear are fixed. No method sees a target trial before choosing.

## From one replay to one decision

1. The [collector](../../scripts/collect_rail.py) reads the [design](design.json) and [base settings](config.yaml). For each combination of bend, starting position, and release, it runs one SoftGym episode. The simulator saves the frames, executed commands, and final cloth mesh. Each episode uses seed 0, 128-pixel images, and one snapshot per 50 physics steps plus endpoints.
2. The [scorer](../../src/cloth_transfer/evaluation/rail.py) measures the fraction of cloth particles beyond the rail. Its operational retention check requires at least 1% of the cloth near the upper rail surface and at least 1% hanging below the rail center on each side, within the rail span. The upper-surface tolerance is 0.0125 simulator units. A shot that misses this check receives an extra 1.0 in training cost, on top of absolute fractional overhang error. Evaluation reports missed hangs separately.
3. The [training script](../../scripts/learn_rail.py) pairs each retained training demonstration with another training material at the same start. One example has four labels, one observed cost for each possible target release. Training uses bend coefficients 0.03, 0.18, 0.6, and 1.0, three initial positions, and two possible source releases. The finite grid lets many examples share the same real simulated rollout.
4. The [policy](../../src/cloth_transfer/models/rail_policy.py) reads the initial, last recorded hold, last recorded drape, and final settled images. It averages each into a 16 by 16 grayscale thumbnail and concatenates the pixels in time order. PCA, fitted on training inputs, reduces these to six visual features. Both networks have hidden layers of 16 and 8 units and four output costs. The material-aware network adds the standardized log bend coefficients of source and target. Each network picks the release with the lowest predicted cost. The copy baseline chooses the demonstrated release directly.
5. Both models see the same training examples and train once with seed 7. Validation uses target bend 0.4. Test uses bends 0.1 and 0.8. The source at validation and test is the familiar firm demonstration at bend 1.0. Only target materials are held out. Starting poses and source clips are shared with training. All three methods' test choices are saved before the first test execution. Identical choices at the same start and material share the same target execution, so simulation variability cannot break that tie.

## Reproducing the run locally

Use the WSL GPU launcher for simulation and a separate CPU learning environment with the project's `rail-learning` extras. From the repository root in Ubuntu, run the following in order on a fresh experiment record with the same design. For this completed record its output directory contains the frozen decisions.

```bash
exp=cloth_transfer/experiments/rail-video-and-stiffness
learn=~/.local/share/cloth-rail-pilot/learning-env/bin/python
export PYTHONPATH=cloth_transfer/src
export OPENBLAS_NUM_THREADS=1
python3 cloth_transfer/scripts/collect_rail.py "$exp"
"$learn" cloth_transfer/scripts/learn_rail.py "$exp" train
python3 cloth_transfer/scripts/collect_rail.py "$exp" --frozen-test
"$learn" cloth_transfer/scripts/learn_rail.py "$exp" score-test
```

The simulator ran in Docker on the local RTX 5090 with the existing cloth-only PyFlex build and software rendering. The CPU environment used Python 3.12.3, NumPy 2.5.5, Pillow 13.0.0, and scikit-learn 1.9.1. The checkout was `jaron/cloth-rail-pilot` at `a9fd0ea` with the local draping, matched-start, collector, scorer, and policy changes. The [local outputs](../../runs/20261130T185745621787Z-jaron-rail-video-policy-890da52e) include the replays, fitted model pipelines, frozen choices, training times, and per-task scores.

## Training and validation

The grid contains 48 training executions and 12 validation executions. Two of the 24 candidate source demonstrations missed the retention check. The 22 remaining clips each paired with three target bends, yielding 66 training examples. Failed hangs remained available as penalized target choices. The [source input comparison](../../runs/20261130T185745621787Z-jaron-rail-video-policy-890da52e/source-inputs.png) shows the four thumbnails for each centered firm demonstration.

On six validation tasks at bend 0.4, the average absolute overhang errors were 8.31 percentage points for copying, 7.31 for video, and 5.19 for video with bend coefficients. All six hung under each method. The 60 completed simulator executions reported 308 seconds inside the simulator script in total, excluding Docker startup. The models have 284 and 316 neural-network parameters respectively. Each fit took about 0.02 seconds on CPU. These single-run measurements illustrate where time went in this pilot.

Both L-BFGS fits returned an abnormal line-search termination warning, after 123 and 163 iterations respectively. We retained their fitted weights and froze all 36 method decisions before running either held-out target. The pilot uses one optimizer seed.

## Held-out test

The twelve tasks combine two target bends, three matched starts, and two demonstrated goals. For each method the table reports mean absolute error in percentage points over all tasks, including missed hangs. Identical action choices reduced 36 decisions to 24 distinct held-out executions. Every copied motion matched its source command log.

| Method | Softer target (0.1) | Firmer target (0.8) | Overall | Missed hangs |
| --- | ---: | ---: | ---: | ---: |
| Copy the demonstrated motion | 16.89 | 1.76 | 9.33 | 1/12 |
| Source video | 4.00 | 12.04 | 8.02 | 0/12 |
| Source video and both bend coefficients | 4.00 | 1.76 | 2.88 | 0/12 |

For the centered near-even goal, the source achieved 54.17% overhang. On the softer target, [copying](../../runs/20261130T185745621787Z-jaron-rail-video-policy-890da52e/wsl-drape-20261130T190803169441856Z/index.html) gave 35.42% and the [farther release selected by both networks](../../runs/20261130T185745621787Z-jaron-rail-video-policy-890da52e/wsl-drape-20261130T190811203780921Z/index.html) gave 50.59%. On the firmer target, [video alone](../../runs/20261130T185745621787Z-jaron-rail-video-policy-890da52e/wsl-drape-20261130T190932485009908Z/index.html) overshot to 66.67%. The [material-aware choice](../../runs/20261130T185745621787Z-jaron-rail-video-policy-890da52e/wsl-drape-20261130T190925988459133Z/index.html) copied the source release and gave 52.08%.

The bend input let the model change its decision for the same clip. Across these two materials its behavior also has a simple description: move one release farther for the softer target and copy for the firmer target. A hand-coded rule learned on the training materials would be an informative comparison. New reference clips, new poses, more held-out materials and repeated executions would be needed to measure generalization beyond this grid. This experiment supplies bending stiffness as an input and does not test stiffness estimation from video.

The collector retained three rejected validation resets. Each failed before the first motion and was repeated with the original tolerance. All 84 scored executions passed the reset check. The [frozen choices](../../runs/20261130T185745621787Z-jaron-rail-video-policy-890da52e/test_choices.json) predate every test manifest. The [per-task scores](../../runs/20261130T185745621787Z-jaron-rail-video-policy-890da52e/test_scores.json) include the realized overhang, retention flag, and target replay folder.
