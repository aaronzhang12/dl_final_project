# Probe-conditioned versus image-only learning: approved bounded first run

Aaron has approved the bounded two-job run below. Environment preparation and
submission are tracked separately in the learning-v1 ledger. Local tests use synthetic
features and a fixture backbone/checkpoint; they are not learning results.

## Matched methods

All three use the same frozen official DINOv2 ViT-S/14 backbone and preprocessing:
CLS plus a row-major 2x2 patch pool gives 1,920 features per RGB frame.
The existing source-pinned cache and Stage A trainer remain available.

- **Image only:** pre-motion RGB features plus candidate trajectory parameters;
  the eight material inputs are constant zeros.
- **Probe GRU:** 32 frames per lift/pull clip -> Linear1920/64, LayerNorm, GELU,
  GRU64 -> eight numbers. Stage A uses paired agreement, variance and covariance
  penalties. Freeze the encoder and average one lift and one pull embedding.
- **Pooled video:** average both clips across time, then train a Linear1920/8
  projection jointly with the predictor. This isolates having probe information
  from using temporal recurrence.

All predictors project the initial image to 64 values and concatenate image64,
material8, and action9; an MLP uses hidden widths 128 and 64 and a scalar output.
The layfold action schema has **nine** values: transition x/y, lay duration, and
six lay Bézier offsets. This is explicitly different from the original eight-
parameter single-phase fold. Hang height=.42, fold duration=1.5, arc=.08 and
settling=1.5 are fixed. Do not mix old and new action-schema checkpoints.

AdamW uses lr=.001, weight decay=.0001 and batch size32, up to100 epochs with
15-epoch patience. Actions and frozen embeddings use training-only normalization.
Validation MSE selects the checkpoint; selected-action quality, oracle regret and
a training-selected shared trajectory are logged at every epoch. Do not claim a
useful selector based on MSE alone. Stage A must pass its non-collapse gate.
No weights of the DINO backbone or Stage A encoder update in Stage B.

## Observation and leakage controls

Use only the six .42-height candidates in `configs/learning_comparison.json`.
For each material/repeat, choose the `clear_hang` frame at or immediately before
task_start_time and reuse it for every candidate. Different setup heights cannot
be selected using candidate-specific observations that would require executing
each setup. This deliberately narrows the original pilot's selection problem.

The recorded 960x660 composite contains command graphics and text. Crop exactly
[0,30,480,510] to its raw top-camera panel before DINO. Never feed the composite,
side panel, timestamp, labels, command schematic or final folded image to a model.
Visible picker geometry remains in this initial-image control; the probe RGB
allowlist must use the approved cloth-only recordings. Commands, stiffness,
particle geometry and contact diagnostics are never neural inputs. Candidate
trajectory parameters belong in the outcome predictor, not the material encoder.

Split by physical material across both stages, never by episode or repeat.
The cache loader rejects candidate-dependent image/probe features, duplicate
rows, test access, nonfinite values, unsafe paths and mismatched cache hashes.
Selection evaluates identical complete measured action grids; the oracle only
reports an upper bound and never chooses the model's action.

## Approved first run

The four-material corpus is calibration data already inspected repeatedly.
Use train={firm,both_soft}, validation={stretch_soft,bend_soft}, no test split.
This is a wiring/feasibility check, not an unbiased generalization experiment.
Two training materials are especially insufficient to establish an eight-
dimensional representation; a collapsed encoder is a valid stop outcome.

Existing 1.8-second probes match only firm exactly. The similarly named soft
probes changed shear and MUST NOT be paired with these fold labels. Propose eight
fresh standardized probe clips (lift and pull on all four materials) for consistent
provenance. Reuse the 48 existing same-height fold recordings; no new folds.
Use independent clip-constant appearance augmentation for lift/pull. Reusing a
probe across fold repeats does not create another independent material sample.

Approved cap: one 10-minute GPU allocation for eight
probes, then one 20-minute GPU allocation for feature extraction and both learning
stages across three methods/two seeds; 32GiB/four CPUs each, no retries. Confirm
probe validity and the pinned modern learning environment before the second job.
Stop if the bounded runtime is insufficient. Use `scripts/oscar_learning_campaign.py` with a dedicated ledger for submission;
the payload CLIs do not submit.
The legacy SoftGym environment is separate from the modern learning environment.

Before the full study, collect enough fresh source/validation materials, freeze
the common setup and candidate family, and preserve an untouched test split.
Do not promote this four-material diagnostic into a main result. Contact timing
remains a separate explanatory diagnostic, not an encoder feature.

## Payloads (inside an approved allocation only)

`prepare_comparison.py --screen SCREEN_DIRECTORY --probe-root MATCHED_PROBES
--rgb-root COMMON_ROOT --output DRAFT.json` joins the existing folds and new probe
records. Probe directories must be MATERIAL/lift and MATERIAL/pull. It verifies
exact stiffness, RGB allowlists and identical probe commands, and writes a draft
that requires explicit inspection before changing status to reviewed. Missing
probes fail loudly; no nearest-material substitution is allowed.

`cache_comparison.py` consumes a reviewed JSON manifest with:
- schema_version1, status="reviewed", purpose, and probe_protocol_sha256 per probe;
- contexts: material_id, context_id, split, stiffness, task_start_time,
  appearance_seed, image={path,sha256,time,crop}, and probes keyed lift/pull;
- each probe: matching stiffness, protocol_sha256, appearance_seed, and exactly
  32 ordered frames {path,sha256,time} covering0..1.8s;
- folds: episode_id, material_id, context_id, candidate_id, action9 and quality.
Paths resolve under `--rgb-root`. Material IDs and stiffness only validate/join
records; they do not become tensors. Recheck manifests against simulator records
before marking reviewed. Source and checkpoint hashes must be explicit; no latest
Hub download is implicit.

```bash
python cloth_transfer/scripts/cache_comparison.py \
  --manifest REVIEWED.json --rgb-root DATA_ROOT \
  --dino-repo PINNED_OFFICIAL_CHECKOUT --dino-commit EXACT_COMMIT \
  --checkpoint CHECKPOINT.pth --checkpoint-sha256 EXACT_SHA256 \
  --output NEW_CACHE --device cuda
python cloth_transfer/scripts/train_encoder.py \
  --cache-index NEW_CACHE/probe-index.json --output NEW_ENCODER --device cuda
python cloth_transfer/scripts/train_predictor.py \
  --cache-index NEW_CACHE/fold-index.json --method probe_gru \
  --encoder NEW_ENCODER/encoder.pt --output NEW_GRU_PREDICTOR --device cuda
python cloth_transfer/scripts/train_predictor.py \
  --cache-index NEW_CACHE/fold-index.json --method image_only \
  --output NEW_IMAGE_PREDICTOR --device cuda
python cloth_transfer/scripts/train_predictor.py \
  --cache-index NEW_CACHE/fold-index.json --method pooled_video \
  --output NEW_POOLED_PREDICTOR --device cuda
```

Repeat with explicit seed0/1 and distinct outputs. Review validation selections,
regret, shared-action quality, collapse diagnostics and selected rendered folds.
Training artifacts record seed, selected epoch, feature/encoder hashes and all
normalization statistics. Reusing output directories fails instead of overwriting.

Reference: [official DINOv2 source and pretrained backbone](https://github.com/facebookresearch/dinov2).

## Campaign commands

After the pinned source/checkpoint and modern Python prerequisites are present,
commit/push a clean snapshot, then run locally:

```bash
python cloth_transfer/scripts/oscar_learning_campaign.py init --approved-by Aaron
python cloth_transfer/scripts/oscar_learning_campaign.py submit --stage probes
python cloth_transfer/scripts/oscar_learning_campaign.py resume
# Inspect actual probe renders and provenance before recording evidence.
python cloth_transfer/scripts/oscar_learning_campaign.py review --evidence "ACTUAL FINDINGS"
python cloth_transfer/scripts/oscar_learning_campaign.py submit --stage learning
python cloth_transfer/scripts/oscar_learning_campaign.py resume
```

The separate ledger permits one attempt per stage. A failed Stage A non-collapse
gate is recorded as skipped GRU for that seed; the already-planned image and pooled
controls still run. Other payload failures stop the allocation. No automatic
training retries, new seeds, changed physics, or extra jobs are allowed.

## First execution and prepared compatibility repair

Probe job9016746 completed8/8; learning job9017010 failed before extraction
because the pinned DINO model implementation uses Python3.10+ annotation syntax.
The original Python3.9 hub-only import check did not catch its lazy model import.
See `results/learning-v1.md`. Prepared runtime now uses Python3.11.11 via Oscar
module `python/3.11.11-5e66` and a separate `cloth-transfer-learn-py311` environment.
The preflight imports the actual vision-transformer module without constructing
a model. GPU forward validation still belongs inside an approved allocation.
No retry has been approved; the original two-job ledger remains exhausted.

## Approved repair completed

Aaron approved one additional20-minute allocation after9017010. The runner
records `approve-repair`, retains the original failure, and caps total jobs at
three. Repaired job9017777 completed: real feature caching and both baseline
seeds succeeded; both GRU seeds failed the variance gate. See
[execution report](../results/learning-v1.md) for the numerical and visual review.
No further retry or collection budget remains.
