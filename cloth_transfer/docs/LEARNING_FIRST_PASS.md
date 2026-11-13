# First-pass probes, representation learning, and folding pilot

Historical preparation notes. For the implemented Stage B comparison and current
proposed run, see [LEARNING_COMPARISON.md](LEARNING_COMPARISON.md).

## What is implemented, and what is not

Implemented locally: deterministic draft material/episode manifests, material
split validation, frozen DINOv2 feature-cache entry point, 64-hidden-unit GRU,
8-D VICReg-style objective, source-only training/validation entry point, and a
bounded folding-pilot script. Unit tests include synthetic feature extraction and
training fixtures. Those fixtures are not cloth-learning results.

Not yet established: real DINOv2 checkpoint/cache on Oscar, a trained material
representation, folding-pilot outcomes, success thresholds, or a frozen main
dataset. No new jobs are launched merely by creating these files. The completed
calibration-v2 campaign remains stopped. Its remaining budget is not repurposed.

## Scientific interpretation

The folding experiment is not another encoder probe: it is a task-feasibility
pilot. Execute the same four trajectories on each of four calibration materials,
twice (32 folds). One repeat is 16 episodes. Inspect final renders and the
quality matrix, with higher quality better:

1. A fixed trajectory obtaining different scores demonstrates sensitivity.
2. A material-dependent change in trajectory ranking supports conditional choice.
3. Compare the best average fixed trajectory with per-material in-sample best
   choices, and compare rank differences with repeat variation.

A single trajectory may still work for every material. Ranking reversals or
different best sampled actions do not prove that different trajectories are
strictly required for success. Success criteria are not calibrated yet; a heap
or displaced cloth must not be labeled successful just because its score improves.
Do not tune ranges on test materials or automatically run a larger sweep.

The pilot fixes shear at 0.9 and crosses stretch {0.2,0.8} with bend {0.03,1.0}.
Shared trajectories compare low/medium/high arcs at 2s and a medium arc at 1s;
physics dt and settle time remain fixed. Repeats measure run variability, not
additional independent materials. The script records failures and stops early
on crashes/timeouts, rather than using the rest of a failing allocation.

## Draft splits

`configs/probe_v1_draft.json` contains 24 training, 6 validation, and 8 test
physical configurations, and 196 planned probe records (144/36/16). These are
planned episodes, not recordings. All repeats of a physical configuration share
one split. Shear stays 0.9. Sampling uses linear stretch and log10 bend, with
minimum Euclidean separation 0.085 in that normalized two-dimensional space.
This is a predefined first-pass design choice, not a validated optimum.

Existing calibration configurations with matching fixed shear, plus folding-pilot
configurations, are excluded with the same separation rule. Existing calibration
videos are debug data, never retrospectively assigned as held-out test results.
The test split is an untouched manifest reservation; no test features are loaded
by the training/cache entry points. Freeze the draft only after pilot review.
If physics or labels change, create a new dataset version, not an in-place rewrite.

```bash
# From repository root; refuses to overwrite an existing manifest.
python3 cloth_transfer/scripts/prepare_splits.py --output /tmp/probe-v1-draft.json
python3 cloth_transfer/scripts/fold_pilot.py --repeat 0 --dry-run --output /tmp/fold-plan-unused
```

The future collector must write each planned episode under its `directory` in
the dataset RGB root, using that material's settings and the fixed probe script.
Do not substitute debug-view picker images for the RGB-only model allowlist.
An independent appearance seed per clip applies clip-constant brightness,
contrast, and saturation before feature extraction; it does not change physics.
These simple augmentations need an appearance-sensitivity check before claims
of material invariance; they are not a guarantee against visual shortcuts.

## Separate modern learning environment

Never install these packages into the Python 3.6 SoftGym environment.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r cloth_transfer/containers/requirements.learning.txt
PYTHONPATH=cloth_transfer/src .venv/bin/python -m unittest discover -s cloth_transfer/tests -v
```

The listed versions were installed and CPU unit-tested on Aaron's Mac. Oscar CUDA
compatibility and throughput still need their own smoke test in an allocation.

Use a clean clone of the official HTTPS DINOv2 repository, pin an explicitly
reviewed commit, download the official ViT-S/14 weights, and record their SHA256.
No floating Hub download occurs in the cache script. The caller supplies both
the source revision and expected checkpoint digest; a checksum records identity
but does not itself establish download authenticity.

```bash
.venv/bin/python cloth_transfer/scripts/cache_features.py \
  --dataset cloth_transfer/configs/probe_v1_draft.json \
  --rgb-root /PATH/TO/COLLECTED/DATASET \
  --dino-repo /PATH/TO/PINNED/dinov2 --dino-commit FULL_GIT_SHA \
  --checkpoint /PATH/TO/OFFICIAL/vits14.pth --checkpoint-sha256 SHA256 \
  --output cloth_transfer/data/probe-v1-cache --device cuda
```

This command deliberately refuses a draft unless `--allow-draft` is supplied for
debugging. It also requires all planned train/validation recordings; it is not a
collector. RGB frames resize to 224 square with no cropping, ImageNet normalization,
and one appearance transform held constant through each clip. Class token plus
row-major 2x2 patch means give 1920 values per frame. Cache keys include source,
checkpoint, preprocessing, augmentation, episode, dataset, and image hashes.

## GRU objective

Each clip produces `32x1920 -> projection64 -> GRU64 -> embedding8`.
Only the projection, GRU, and output layer train. A paired lift and pull clip of
the same material should agree in embedding space. Configuration identity forms
pairs but is not an input feature or a regression target.

The loss on the final 8-D vectors is `25*agreement + 25*variance + covariance`:

- Agreement reduces paired mean squared distance.
- Variance discourages constant dimensions across materials in a batch. It does
  not require every distinct material to have a different embedding.
- Covariance penalizes off-diagonal covariance. Decorrelation is not statistical
  independence and does not assign each dimension a physical meaning.

No explicit negatives, stiffness labels, commands, future-frame prediction, or
fold-quality labels enter this stage. Similar-response materials may be nearby.
The hypothesis is that cross-probe agreement preserves material-related behavior;
it does not guarantee useful folding features. Compare against static and pooled
video baselines, then judge actual held-out folding outcomes in Stage B.

```bash
.venv/bin/python cloth_transfer/scripts/train_encoder.py \
  --cache-index cloth_transfer/data/probe-v1-cache/index.json \
  --output cloth_transfer/runs/encoder-seed0 --seed 0 --device cuda
```

Training samples one lift/pull pair per distinct training material per batch,
uses a deterministic validation pair, and selects only noncollapsed validation
checkpoints. The minimum per-dimension std gate of 0.1 is a preliminary safeguard,
not a validated hyperparameter. Logs contain agreement, variance/covariance
penalties, and minimum std. Reject all collapsed checkpoints rather than silently
deploying the final epoch. Additional appearance-sensitivity and temporal-order
evaluations remain to implement before the full study.

After Stage A, freeze the encoder and average the two clip embeddings for each
material. Stage B will learn fold quality from this vector, the initial image,
trajectory parameters, and measured outcomes. It is now implemented in `scripts/train_predictor.py`; see the comparison guide.

## Fold execution, after allocation approval

Aaron approved the new budget of two single-GPU jobs, ten minutes/32 GiB each,
one 16-episode repeat per job. The dedicated runner reuses the shared remote
lock, immutable Git snapshots, submission-intent markers, reconciliation, and
safe artifact extraction. It enforces two jobs total without automatic retries.
From a clean committed/pushed checkout:

```bash
python3 cloth_transfer/scripts/oscar_fold_campaign.py init --approved-by Aaron
python3 cloth_transfer/scripts/oscar_fold_campaign.py submit --repeat 0
python3 cloth_transfer/scripts/oscar_fold_campaign.py resume
python3 cloth_transfer/scripts/oscar_fold_campaign.py submit --repeat 1
python3 cloth_transfer/scripts/oscar_fold_campaign.py resume
open cloth_transfer/runs/campaigns/fold-pilot-v1/index.html
```

Repeat 1 is blocked until repeat 0 passes artifact checks. The local review page
has synchronized actual-time playback, final-frame comparison, all episode replay
links, and a descriptive comparison of rankings and repeat differences. It must
be inspected by the coordinator; collection success is not folding success.
Within an approved allocation and committed snapshot, the payload is:

```bash
bash scripts/oscar_runtime.sh exec python scripts/fold_pilot.py \
  --repeat 0 --output "$HOME/scratch/cloth-transfer/runs/FRESH_FOLD_RUN/repeat-0"
```

Use an absolute script path when not in the implementation directory. Results
include manifests, geometry, quality components, replay links, and rankings.
The main dataset's success thresholds and full training allocation are not approved
by this pilot budget.

References: [official DINOv2](https://github.com/facebookresearch/dinov2),
[VICReg](https://arxiv.org/abs/2105.04906), and `PROJECT_SPEC.md`.
