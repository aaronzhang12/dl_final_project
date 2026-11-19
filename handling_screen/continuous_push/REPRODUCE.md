# Reproduction and data dictionary
The CPU run uses Python 3.9, PyBullet, NumPy, SciPy, PyTorch, Matplotlib and Pillow. Video export uses an H.264-enabled FFmpeg on PATH or OpenCV's avc1 encoder. Set VIDEO_PYTHON to a Python interpreter with OpenCV when the simulation environment lacks it. Six local CPU processes run independent simulations. PyTorch uses two CPU threads.

## Rerun from scratch
Activate the environment, choose new output directories, and run the stages from the repository root. The shell script renders the high-resolution pilot before screening and fitting. The pilot stops the pipeline unless the fingertip starts clear, contacts the object on over 95% of strokes, and the fresh build-specific gain exceeds mean absolute repeat change.

```sh
export CONTINUOUS_DATA="$PWD/handling_screen/data/reproduce-continuous/data"
export CONTINUOUS_OUT="$PWD/handling_screen/data/reproduce-continuous/results"
bash handling_screen/continuous_push/run.sh
```

## Recompute from the recordings
To skip recollection, extract the observation archive into the data directory and point the output variable at the publication directory. The following commands recompute the scores and figure. Frozen inference additionally requires the source data, which the same archive contains. Run `policies.py test` to regenerate the full set of choices before `executions.py` if reproducing the selected pushes.

```sh
export CONTINUOUS_DATA="$PWD/handling_screen/data/replay-continuous"
export CONTINUOUS_OUT="$PWD/handling_screen/continuous_push"
mkdir -p "$CONTINUOUS_DATA"
unzip -oq "$CONTINUOUS_OUT/observations-and-executions.zip" -d "$CONTINUOUS_DATA"
cd "$CONTINUOUS_OUT"
python analysis.py
python figure.py
python audit.py
```

## Units and keys
All directions and goal yaws in settings/commands are degrees. Commands are fractional contact, stroke direction, stroke length in mm and duration in s. Goal x/y are relative displacements in world-aligned table axes, in mm. Builds 0/1 have low friction and 2/3 high friction; within each pair the load side reverses. Exterior is the independent resampling unit. Confirmation goals 0–11 span the continuous region, 12–15 are the legacy goals, and 16 is the standardized full push's designated goal.

- [Frozen settings](settings.json) include every exterior ID and the exact 512-command bank in prefix order. The per-build training extensions come from `data.extra`. [Practice design](practice.json) records the assigned goals and reference action indices. [Freeze manifest](freeze.json) identifies the validation-selected prior, common ridge penalty and model/design hashes.
- [Per-execution ledger](rollouts.csv.gz) includes every source/validation/confirmation rollout contributing endpoints, the command, perturbation seed, relative motion and absolute start/final pose. A nudge uses a fixed +12 mm lateral offset and has a blank fractional-contact field. World xyz are meters; absolute headings are radians. `start_yaw_rad` is the initialized heading used by the locked score. Tilt is max absolute final roll/pitch. The development comparison is in a separate [array archive](development-rollouts.npz).
- [Observations and executions](observations-and-executions.zip) stores one NPZ per exterior and stage. In train/val/test files, `clips[build, recording, interaction, frame, y, x, rgb]` holds unannotated native 96 × 96 RGB. Slots 0 and 1 are nudge and full. `views[build, query_reset]` holds the image before fingertip insertion. `probes`, `endpoints`, and `support` store 12 values per execution in the same order as the ledger's final 12 columns. Each practice supplies one scalar against its assigned goal. The test observation files contain no query endpoint.
- The archive's `all512` files index build and command. Test diagnostic labels are from perturbation slot 90, distinct from query slots 40 and 41. In `executed` files, `query` rows contain build, query reset, command index and the 12 endpoint values. `oracle` contains build, goal, bank size, apparent winner and its diagnostic error. `first` and `directed` record goal-directed first attempts and the updated second choices. Success analysis censors after two interactions.
- [Query choices](choices.csv.gz) joins each controller/budget/bank to its scored action by exterior, build and query reset. [Ranking traces](ranking-examples.json.gz) include the frozen and updated scores for all 512 commands, their final ranks, practice labels and predictions, and four fitted coefficients for the first four confirmation exteriors. Each row uses the first query start and first continuous goal. [Replay cases](examples.json) connect the films to these logs.
- [Results](results.json) hold the combined, translation, heading and tolerance outcomes; continuous and legacy goals; family and friction splits; paired bank gains; cost accounting; and immediate-success analysis. Per-decision scores are deterministic given a checkpoint. Confidence intervals quantify sampling of new exteriors for this fitted controller. They do not estimate variability across independently trained networks or independently drawn action banks.

## Implementation
[Physics and camera](physics.py) reuse the original reset and object definitions. [Development gate](pilot.py) and [coverage check](dev_checks.py) set the eligible goal region. [Smooth correction functions](surface.py), [RGB and scalar scorers](learn.py), and [validation and frozen selection](policies.py) run before the [execution stage](executions.py). [Analysis](analysis.py) reads the actual final poses. [Audit](audit.py) checks legacy and new physical replays, the metric, distinct novel actions and the ranking traces.

The recorded environment was Apple arm64 with PyBullet 3.2.7, NumPy 1.26.4, SciPy 1.13.1, PyTorch 2.5.1, Matplotlib 3.9.4 and Pillow 11.0.0. On a restricted macOS shell, setting `KMP_USE_SHM=0` and `OMP_NUM_THREADS=2` avoids OpenMP shared-memory initialization failures. The [shared-policy diagnostic](SHARED_DIAGNOSTIC.md) includes a separate fully rehearsed menu and a validation choice between the two menu sizes. Both are labeled separately from the unseen-command test.

## What runs at each decision

The 64 reference commands form a scrambled Sobol design. Every source build executes them along with 64 other Sobol commands from a unique per-build scramble. The 448 additions use a separate scramble. We verified exact numerical disjointness from all 16,448 unique training commands. All action ranges are shared. The robot places the fingertip using the visible exterior footprint and starting pose. Only the simulator and evaluator access the object's true load, friction and radius. Center distance and the symmetry-adjusted heading chord are combined in quadrature.

The learned frame projection maps a downsampled RGB frame to 48 features. A GRU processes the twelve projected frames and a linear layer returns eight numbers. The full-push and nudge networks start from identically seeded architectures and each gets 512 training clips from the same 256 builds, 1,800 optimizer steps and the same checkpoint schedule. The error head gets the probe code, 12 task-image features, continuous goal/action parameters and the smooth source-mean error. It learns an additive correction to the source mean. A shared neural scorer has a constant visual input. The three-value visual control estimates the blue silhouette's centroid displacement on a calibrated top view and uses its angular moments to estimate yaw. No exact endpoint is fed to a video or motion-summary scorer. On test clips the RGB tracker averaged 1.65 mm / 3.75° measurement error for the nudge and 5.61 mm / 7.55° for the full push (degrees exclude cylinders). This difference in measurement quality matters when interpreting the stronger full-video result.

For adaptation, center each source build's measured table about the mean across builds. Project onto its top four principal directions. Smooth each direction with Gaussian kernel ridge interpolation over normalized numeric goals and actions, then whiten jointly on the common source grid. This yields four continuous features for *any* goal and candidate, including all 448 new commands. Choose five distinct source reference actions greedily for their regularized information gain, including opposite offset signs in the first two. On the target build fit four coefficients to that controller's practice residuals, using its own original predicted errors and one observed scalar per practice. All candidate actions get their corresponding query features multiplied by the same four fitted coefficients. No encoder, function or network weight updates on confirmation.

## Time and compute

| Operation | Measured local CPU wall time |
|---|---:|
| 4,096 contact-checked development executions, six workers | 11.68 s |
| Training-bank collection, including 32,768 task pushes and RGB collection | 121.06 s |
| Nudge-video / full-video network fitting | 9.12 / 9.74 s |
| One cached-context decision, scoring 64 / 512 candidates (100 calls) | 0.15 / 2.35 ms |
| One standardized full push, physics only / with 12 native 96-square frames | 9.68 / 18.75 ms |
| Same full push with 20 native 960 × 1080 presentation frames for one panel | 1.66 s |
| 39,467 distinct matched query executions, plus goal-directed bookkeeping and first attempts | 98.31 s |

Each nested-bank comparison reuses one vector of 512 predictions. Taking its prefix yields the exact same checkpoint's 64-way decision. A deployed decision executes one winning push. The paired study executes both winners when they differ. The 39,467 query rows include the extra diagnostic and goal-directed choices. Full enumeration is a separate diagnostic cost of 16,384 actions on eight confirmation exteriors (and 40,960 validation actions). All 293,760 main decisions are in the choice log. The small models trained locally; simulation and high-resolution rendering dominated. [Timing audit](audit.json) · [Training profiles and checkpoint selection](training.json)

Every MP4 is H.264 at 1920 × 1080 and 24 fps. Each paired panel is rendered directly at 960 × 1080 with the same camera and physical scale, then annotated. Native 96 × 96 model RGB is rendered separately. White outlines show the start, gold the goal and green the final planar pose. The final frame holds for 1.25 s. The example films illustrate individual decisions. Aggregate statistics include losses and tipped containers even where a planar outline is a poor description of their physical state.

A clean replay from the published archive reproduced the choices, ranking traces and numerical analyses exactly. Re-execution matched endpoints on all 40 confirmation exteriors and on 67 sampled historical 16-command executions. The original and continuous scoring routines agreed to less than 3 × 10⁻¹⁴ mm in the parity check. [Verification](audit.json)
