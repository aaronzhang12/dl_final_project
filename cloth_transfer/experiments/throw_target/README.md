# Throw-to-target learning experiment

## Results on four unseen cloths

We tested whether watching a simulated cloth being lifted and pulled improves prediction of its signed landing offset at a given throw speed. We collected 15 throws per material, covering five speeds and three starting positions. Eight materials supplied 120 training throws, two supplied 30 validation throws, and four supplied 60 test throws. Each material belonged to one split. [Study plan](study14.json)

The speed baseline predicted the mean training offset at each speed. Both neural predictors combined speed with frozen DINOv2 features of a pre-throw image. The video model also received features averaged over the 32 frames of each of two probes. We trained the projections and regression heads from scratch with two random seeds and selected each checkpoint by validation RMSE. [Model](../../src/cloth_transfer/models/quality_predictor.py) · [Trainer](../../scripts/train_throw.py)

| Inputs | Validation RMSE | Held-out RMSE |
| --- | ---: | ---: |
| Speed | 0.01761 | 0.01574 |
| Speed + image | 0.01353 | 0.01856 |
| Speed + image + lift/pull videos | 0.01413 | 0.01779 |

RMSE measures landing-offset error along the throw direction in simulator units. Each neural score is the mean of the two seed-specific RMSEs. Adding videos reduced held-out RMSE by 4.1% relative to the still-image predictor, with lower error on three of four materials. The speed-only baseline had the lowest held-out RMSE overall. With four test materials, the comparison supports a conclusion about this simulated task and these tested cloths. [Per-cloth and per-seed table](../../results/throw-study14/material_results.csv) · [Aggregate results](../../results/throw-study14/summary.json)

![Landing-offset RMSE for each method on the four held-out cloths](../../results/throw-study14/held_out.png)

The local run records identify the training and test episodes, fitted checkpoints, and hashes of the checkpoints used for scoring. [Training index](../../runs/throw-study14/fit/episodes.json) · [Fitted models](../../runs/throw-study14/fit/runs.json) · [Held-out run](../../runs/throw-study14/held-out.iTkQScP9/test/)

The predictor estimates signed landing offset in simulator coordinates: final cloth-center x minus target-center x. A positive value means overshoot. At decision time, choose the candidate whose predicted offset is closest to zero. Evaluate that decision using the **measured horizontal center distance divided by cloth width**, which also accounts for lateral error. Keep particle error, flight distance and settling flags for interpretation. Completed trials with poor or unsettled landings remain in the data. An incomplete grid prevents model comparison. The summary command also shows missing or failed episodes.

## First real checkpoint on the Mac

Start in the local `cloth_transfer/` directory. Once the six-throw Oscar job finishes, replace the example placeholder in the first command with its actual numeric job ID.

```bash
job=YOUR_THROW_JOB_ID
mkdir -p runs/throw-inputs
scp -r "mgkorimi@ssh.ccv.brown.edu:scratch/cloth-transfer/runs/throw-$job" runs/throw-inputs/
py=/opt/anaconda3/envs/csci2470/bin/python
"$py" scripts/throw_data.py plan pilot "runs/throw-inputs/plan-$job.json"
"$py" scripts/throw_data.py summarize --plan "runs/throw-inputs/plan-$job.json" --throws "runs/throw-inputs/throw-$job"
"$py" scripts/run_throw_learning.py pilot --throws "runs/throw-inputs/throw-$job" --output "runs/throw-learning-$job"
```

The last command trains **speed-only and static-image** predictors without any probe collection. The Mac's existing Python 3.11 learning environment and the hash-checked DINOv2 files under `external/throw-learning` work on CPU. On a fresh checkout, install the learning requirements in a separate Python 3.11 environment and run `bash scripts/setup_throw_backbone.sh`. Keep this environment separate from legacy PyFlex.

To add the pooled-video pilot, also supply `--probe-pair firm=../dl_proj --probe-pair bend_soft=/path/to/bend_soft/pair-00` and a new output directory. Each referenced directory must contain both `lift/` and `pull/`. The validator checks physical properties, timing, command hashes and the ordered RGB allowlist. The project-local `../dl_proj` folder holds the previously verified firm probes. Frozen features from its 64 real frames are in `runs/throw-features-firm/pair.json`; pass `--reuse-pair runs/throw-features-firm/pair.json` to reuse them when the source images, transform and backbone match. The study and new probes use the 3.22-second protocol to match those clips.

The original throw manifests contain no dedicated initial-image entry. Step 200 (`frames/00200.png`) is the last saved frame during the common hanging setup, before the first speed-dependent step. The loader takes that frame from the drop trial as the **single shared observation for all speeds at that material/start**. This prevents candidate-specific outcomes or post-release images from leaking into selection.

Look in `METHOD-SEED/history.json` for the neural training curve, `predictor.pt` for a reloadable checkpoint, and `metrics.json` for signed offsets and selections. `pilot_in_sample` is a wiring and fitting check. Test evaluation rejects pilot checkpoints.

## Move collection code to Oscar

Use the same reviewed checkout on both machines. For a local-only change, the following copies just the required simulation files. Run it from the Mac's `cloth_transfer/` **after the original pilot job finishes**, so the already-submitted job continues to use its original source.

```bash
rsync -rtR scripts/{throw_pilot.py,collect_throws.py,oscar_throw_collect.sbatch,throw_data.py} \
  src/cloth_transfer/data/throws.py mgkorimi@ssh.ccv.brown.edu:projects/dl_final_project/cloth_transfer/
```

On Oscar, from `~/projects/dl_final_project/cloth_transfer`, collect the missing pilot pair:

```bash
work="$HOME/scratch/cloth-transfer/throw-learning"
mkdir -p "$work"
python3 scripts/throw_data.py plan pilot "$work/pilot-plan.json"
sbatch --output="$work/collect-%j.log" scripts/oscar_throw_collect.sbatch \
  "$work/pilot-plan.json" "$work/pilot-data" bend_soft probes
```

The pair lands under `$work/pilot-data/probes/bend_soft/pair-00`. Copy it to your Mac alongside the firm probes for the optional pooled pilot. Generate each plan once. Existing plan and result files are preserved.

## Study collection and splits

After reviewing pilot reachability, settling, speed range and measured cost, generate and inspect the proposed plan. The generator uses 24 training, 6 validation and 8 held-out material configurations. The pilot materials are excluded; shear, mass, camera and geometry are fixed within each protocol. Five actions (stationary drop and moving speeds 0.2/0.4/0.6/0.8) and three matched horizontal offsets produce 570 placements. At each offset both the hanging start and release coordinates shift together; the target stays fixed. The default uses three lift/pull pairs per training material and one per validation/test material, for 172 physical clips. Deterministic repetitions are not independent materials. Training features apply clip-constant appearance transformations to individual probe clips. These are proposed settings to freeze before gathering the study.

```bash
python3 scripts/throw_data.py plan study "$work/study-plan.json"
sbatch --output="$work/collect-%j.log" scripts/oscar_throw_collect.sbatch \
  "$work/study-plan.json" "$work/study-data" m00 both
```

Time and inspect that first shard before expanding. Use the same command for each remaining material listed in the plan. The collector runs each episode in its own process, locks each material shard, and validates existing completed episodes on restart. A partial episode is retained and reported; archive the failed attempt for inspection before explicitly rerunning that cell. Source snapshots and environment provenance for each allocation live under `study-data/jobs/`. Use a new dataset directory if changing the plan. Keep calibration and evaluation roles separate.

## Train and evaluate

Use the learning interpreter on the machine with the raw data. The learning code reads recorded files and never imports PyFlex. The two output directories below must be new.

```bash
"$py" scripts/run_throw_learning.py fit --plan "$work/study-plan.json" \
  --throws "$work/study-data/throws" --probes "$work/study-data/probes" --output "$work/fit"
"$py" scripts/run_throw_learning.py test --plan "$work/study-plan.json" \
  --throws "$work/study-data/throws" --probes "$work/study-data/probes" --models "$work/fit" --output "$work/test"
"$py" scripts/report_throws.py "$work/test" "$work/report"
```

Fit opens only source and validation episodes. The analytic baseline predicts the mean source offset at each candidate speed. A separate source-best fixed action minimizes actual source center distance. All neural heads share frozen DINOv2 features and a source-normalized action speed. The image model sees the common hanging image. The pooled model also receives mean lift/pull features. Stage A trains a projected GRU to predict matching 8-D embeddings for paired source clips with VICReg. Stage B uses the frozen mean of the two clip embeddings. Each neural model runs with two seeds. The encoder needs at least two materials in each train/validation split and must clear the existing team's validation variance check. A failed variance check is recorded; the other predictors still train. A debug pilot deliberately skips Stage A. The controls therefore produce actual trained neural heads even if a small dataset cannot support a transferable GRU.

Stage B checkpoints are selected by lowest validation action-selection error, with offset RMSE breaking ties. Evaluate once on held-out materials after locking the fit. Each test prediction is reloaded from the saved checkpoint. Reports include measured selections, source-best fixed actions, hindsight best tested actions and signed prediction errors. The report outputs a per-material/per-seed CSV, PNG and material-level paired bootstrap intervals after averaging seeds. With eight test materials these intervals are exploratory.

### Optional learning on Oscar

Transfer the learning scripts, models, lockfile and requirements from this checkout to Oscar before using the batch wrapper. A reviewed branch shared across machines is simplest. For a local-only change, run this from the Mac's `cloth_transfer/`:

```bash
rsync -rtR scripts/{cache_throw_features.py,run_throw_learning.py,train_throw.py,train_encoder.py,report_throws.py,oscar_throw_learn.sbatch,setup_throw_backbone.sh,throw_data.py} \
  src/cloth_transfer/{data/{features,throws},models/{material_encoder,quality_predictor}}.py \
  containers/{throw_learning.lock.json,requirements.learning.txt} \
  mgkorimi@ssh.ccv.brown.edu:projects/dl_final_project/cloth_transfer/
```

Create a modern environment in a CPU allocation; the team previously used the following Oscar module. On Oscar, in `cloth_transfer/`:

```bash
module load python/3.11.11-5e66
python -m venv "$HOME/envs/cloth-transfer-learn-py311"
py="$HOME/envs/cloth-transfer-learn-py311/bin/python"
"$py" -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cu124
"$py" -m pip install -r containers/requirements.learning.txt
bash scripts/setup_throw_backbone.sh "$work/backbone"
```

For GPU training, pass the same fit or test arguments to `sbatch scripts/oscar_throw_learn.sbatch` with `--backbone "$work/backbone"`. The wrapper supplies `--device cuda`. No learning or collection job is submitted by preparing a plan. Full stage outputs are immutable; individual CLI entry points support reusing validated feature files and running one method independently.
