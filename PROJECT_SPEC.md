# Can a New Dog Learn New Tricks

## Project objective

Implement a reproducible deep learning project that learns a compact material representation from non-folding cloth interactions and uses it to select an effective folding trajectory for an unseen material.

The core research question is whether a learned temporal probe representation improves actual folding quality and reduces the number of target-material practice folds needed, relative to static-image and pooled-video controls.

The practical setting is a robot with an existing parameterized folding skill. The task stays fixed while material properties change. We select parameters for that skill rather than learning a general manipulation policy or predicting complete cloth dynamics.

Build the project end to end: simulator adapter, scripted probes and folds, data collection, feature caching, representation learning, outcome prediction, limited adaptation, evaluation, plotting, and documentation. Prioritize a working small experiment before expanding data collection.

## Scope and hardware

- Simulation only, using SoftGym/PyFlex and its NVIDIA FleX backend.
- Linux with an NVIDIA GPU. Target one 24 GB RTX 3090 per process/run. A second GPU, if available through Oscar, can run independent jobs; do not assume a combined 48 GB memory pool.
- One rectangular cloth geometry, one half-fold task, one canonical flat starting pose, one fixed camera, and known corner grasps and placement endpoints.
- Vary bending stiffness and stretching stiffness only. Fix shear stiffness, mass, friction, damping, cloth mesh, solver configuration, and other physical settings.
- Two standardized non-folding probes: lift-release and lateral pull-release.
- An 8-dimensional material embedding, a small GRU, and a small MLP predicting final quality.
- A bounded family of continuous complete folding trajectories executed by two scripted pickers.
- Target practice budgets of 0, 2, and 5 folding attempts.
- Core comparisons are internal. External model comparisons are a separately enabled extension.

Do not add a world model, diffusion policy, LLM controller, real robot integration, learned grasp selection, adaptive probe selection, arbitrary initial configurations, or multiple tasks to the core implementation.

## Research questions

1. Does learned probe conditioning improve folding quality on held-out material settings compared with a static image alone?
2. Does it improve performance relative to simply averaging visual features from the same probe videos?
3. How does any benefit change after 0, 2, and 5 shared target practice folds?
4. Does it reduce the practice needed to reach a validation-defined success threshold?
5. If the core works, do both probe types and temporal order contribute to the result?
6. Optionally, does probe conditioning reduce the source folding data needed for useful performance?
7. In a later external comparison, can direct outcome prediction provide a useful quality–interaction–compute tradeoff relative to dynamics prediction and feedback planning?

Do not assume that the proposed model wins, that it helps at every practice budget, or that an 8-dimensional embedding corresponds to eight identifiable physical properties. Negative results are valid results.

## System flow

```text
STAGE A: SOURCE PROBE TRAINING

Two non-folding clips from the same source material
    -> frozen DINOv2 frame features
    -> trainable frame projection and GRU
    -> 8-dimensional clip embeddings
    -> paired agreement and anti-collapse objective

Freeze the entire material encoder after Stage A.

STAGE B: SOURCE FOLDING TRAINING

Frozen material embedding + initial cloth image + trajectory parameters
    -> trainable image projection and MLP
    -> predicted final fold quality

Supervision: measured final quality of executed source folds.

TARGET MATERIAL

Two fresh probe clips -> frozen encoder -> material embedding
    -> score candidate complete trajectories
    -> scripted controller executes the highest-scoring trajectory

OPTIONAL TARGET PRACTICE

Observe k shared practice folds and their actual outcomes
    -> adapt only the predictor's final linear layer
    -> evaluate on a fresh query fold
```

Computing a new embedding is inference, not a weight update. The deployed selector is probe-conditioned and open loop during the fold; do not describe it as stateless or as feedback control.

## Repository and environments

Create implementation files in a `cloth_transfer/` project directory beside this specification. Preserve existing specification documents and outputs.

Suggested layout:

```text
cloth_transfer/
  README.md
  pyproject.toml
  configs/
    pilot.yaml
    main.yaml
    ablations.yaml
  containers/
    README.md
  src/cloth_transfer/
    sim/             # SoftGym adapter, state resets, rendering, simulator labels
    control/         # Probe protocols, trajectory generator, picker executor
    data/            # Manifests, split validation, collection, feature caches
    models/          # Frozen visual backbone, material encoder, quality predictor
    training/        # Representation and source predictor training
    adaptation/      # Regularized output-layer fitting
    evaluation/      # Support/query isolation, metrics, paired comparisons
    analysis/        # Plots, tables, resource summaries
    cli.py
  tests/
  data/              # Ignored; immutable manifests and collected episodes
  runs/              # Ignored; checkpoints, configurations, logs, predictions
  results/           # Final compact tables, figures, and run summaries
```

Use separate simulation and learning environments. SoftGym has legacy dependencies; do not force PyFlex and a modern GPU PyTorch stack into the same interpreter. Exchange data through versioned files. If the legacy interpreter cannot import the main package, provide a small standalone collection entry point sharing the same data schema.

Inspect and pin a working SoftGym commit/container before implementing against its API. Verify action modes, two-picker support, stiffness parameter ordering, reset behavior, and headless rendering from source rather than inventing APIs. Document Oscar container and GPU-launch requirements once verified. Do not claim the target cluster was tested unless it actually was.

Use PyTorch, the official DINOv2 implementation/checkpoint, NumPy, SciPy, YAML configuration, and ordinary plotting and experiment logging tools. Keep dependencies small and pin the working versions after the smoke test.

## Simulator task and feasibility pilot

### Initial task

Start from a fixed, flat rectangular cloth with known mesh topology and particle correspondences. Fold one half onto the other across a fixed fold line. Use two pickers attached to the two corners of the moving edge. Supply start and target grasp positions from known task geometry.

The stationary half should remain near its starting location. After moving, release the cloth and allow a fixed settling period before scoring. Record grasp, motion, release, and settling failures explicitly.

Use a fixed simulation timestep. Varying trajectory duration changes the number of physics steps; do not change the timestep to obtain different motion speeds.

### Pilot requirements

Before large-scale collection:

1. Verify headless rendering and repeatable saved-state resets on the actual GPU environment.
2. Verify that the intended stiffness settings reach the simulator and identify their actual valid ranges.
3. Produce visible, stable responses to both probes.
4. Produce several successful and unsuccessful folds within the trajectory family.
5. Check that different materials have meaningfully different probe responses and trajectory rankings.
6. Compare with a global fixed trajectory. If one trajectory solves every material equally well, the setup may not expose a benefit from material adaptation.
7. Time resets, physics stepping, rendering, and complete episodes separately. Record peak GPU memory and failure rates.

Start with 6–8 temporary material configurations and approximately 50–100 folding episodes. Do not use test materials to choose ranges or controller bounds. Reserve a fresh test split after calibration.

Freeze the mesh, timestep, solver, physical ranges, probe definitions, trajectory bounds, evaluator, and split manifest before the main experiment. Any subsequent change that affects physics or labels creates a new dataset version.

If SoftGym is unavailable, continue implementing and testing the simulator-independent components with explicitly labeled fixtures. Report the environment blocker and exact attempted setup. Do not silently replace SoftGym or present synthetic fixtures as physical results.

## Probe protocols

Implement two deterministic, parameterized scripts with configurations frozen after the pilot:

- **Lift-release:** grasp a known point or edge, lift by a fixed displacement over a fixed interval, release, and observe deformation and settling.
- **Lateral pull-release:** secure the cloth in a repeatable manner, pull a known point or edge laterally using a fixed displacement profile, release, and observe recovery. Use whatever anchoring/picker mechanism the verified simulator supports; keep it identical across materials.

Reset to a defined start state before each probe and before folding. Probe execution does not leave the cloth in the folding initial state.

Sample 32 RGB frames at fixed relative times covering manipulation and recovery. Store timestamps and known commanded picker targets/grip states. Thirty-two frames do not imply thirty-two physics steps. Render only when needed, while continuing physics steps at the fixed timestep.

The next dataset's agreed observation window is 0–1.8 seconds, fixed across materials. Existing 3.22-second calibration recordings remain unchanged; their shortened review uses existing frames up to 1.79 seconds. Version the final capture schedule before new dataset collection. Frame count/rate is an optional validation-selected ablation at fixed duration, not a material-dependent trimming rule.

Material encoder inputs are ordered RGB frames only. Commands, grip states, protocol IDs, and timestamps are recorded for reproducibility and sampling, never concatenated as model features. Use the same fixed probe commands and capture schedule across all cloth materials; do not adapt probes to material identity or observed response. There are no material names, stiffness values, measured forces, hidden particle states, or final folding frames in the material encoder input.

Vary appearance independently of physics, consistently across frames within a clip. Prefer image-space augmentations after rendering. Do not use simulator particle phase changes as a color augmentation; such changes may alter physics. Apply augmentation before feature extraction and identify the augmentation/cache version.

## Dataset and splits

### Initial main budget

| Partition/activity | Planned size |
|---|---:|
| Source training materials | 24 physical configurations |
| Training probes | 2 probe types × 3 repeats × 24 materials = 144 clips |
| Training folds | 25 continuous trajectory samples per material = 600 episodes |
| Validation materials | 6 separate physical configurations |
| Validation probes | 2 types × 3 repeats × 6 materials = 36 clips |
| Validation folds | 120–240 episodes, including adaptation/search tuning |
| Test materials | 8 held-out physical configurations |
| Test probes | 2 clips per material = 16 clips |
| Test support folds | 2 support sequences × 5 folds × 8 materials = 80 episodes |
| Core test query folds | Up to 480 episodes across methods, seeds, and budgets |

The query budget assumes 3 methods, 2 training seeds, 8 test materials, 2 query reset seeds, and 5 support/budget conditions: one shared k=0 condition plus k=2 and k=5 for each of two support sequences. The initial main plan is roughly 1,300–1,500 folding episodes, excluding the pilot, and 196 probe clips. Counts are planning limits, not evidence that this amount of data will suffice.

Perform the throughput pilot first and estimate total collection and evaluation time before launching the main corpus. Do not launch an unrestricted Cartesian sweep over material settings, probe parameters, initial poses, and actions.

### Split rules

- Hold out entire physical configurations across representation training and folding training. Never split only by clip or image.
- Define splits in normalized physical-parameter space; check for duplicate or effectively duplicate configurations. Fix any minimum separation rule from the pilot/validation design.
- Keep all appearances, probes, and folds belonging to a physical configuration in the same split.
- Main generalization is to held-out combinations within the calibrated physical range. Extrapolation is optional and reported separately.
- Never use test quality, embeddings, or failures to choose model hyperparameters or collection settings.
- Use independent appearances across materials and across positive probe pairs. Material IDs and filenames cannot enter model features.
- Preserve a source-only global fixed-trajectory reference for task sanity checks.

### Episode schema

Use JSON/JSONL manifests plus NPZ or equivalent numeric arrays and RGB frame files. Define and validate the schema centrally.

Every episode includes:

- Schema/dataset version, episode ID, split, physical configuration ID, and episode type.
- Simulator commit/container version, camera settings, mesh and solver identifiers, and random seeds.
- Physical coefficients in privileged metadata, explicitly excluded from learned inputs.
- Initial state identifier/hash, execution duration, step count, and valid/invalid status with reason.
- Reset, simulation, and rendering timings.

Probe episodes additionally include RGB frame paths, timestamps, protocol ID, commanded picker targets/grip states, and appearance augmentation metadata.

Fold episodes additionally include the initial RGB image, eight commanded trajectory parameters, full command history, actual final quality and component metrics, release/settling status, and final diagnostic render. Retain enough privileged final geometry to recompute metrics without rerunning physics where feasible.

Keep support and query roles explicit. Query labels must not be accessible to adaptation code. Record invalid trials without silently dropping failures or replacing them with favorable runs. Distinguish model/action failures from infrastructure failures and define any retry policy before evaluation.

Reuse a simulated outcome only when physical state, material, commands, simulator settings, and relevant seeds match exactly. Log reuse and report physical episodes separately from virtual evaluations. Repeated deterministic resets do not create independent material samples.

## Frozen visual features

Use official DINOv2 ViT-S/14 with all weights frozen and inference mode enabled.

For each frame, concatenate:

- The class token.
- A 2×2 spatial grid formed by pooling patch tokens.

For the standard 384-dimensional ViT-S tokens, this gives 1,920 values. Verify actual tensor shapes from the loaded checkpoint. Preserve a consistent cloth-centered view and preprocessing transform; do not apply unrelated random crops to successive frames.

Cache features with keys including image/episode identity, backbone checkpoint hash, preprocessing, augmentation, token-pooling method, and cache schema version. Backbone extraction must run without gradient storage. Do not cache outputs of trainable projections as if they were frozen features.

Use the same visual backbone and preprocessing in all core methods. Count feature-extraction time separately from model training time. External backbone pretraining is disclosed, not represented as project training cost.

## Stage A material encoder

### Architecture

Per clip:

1. Frozen frame features: `[batch, 32, 1920]` for the chosen checkpoint.
2. Trainable linear projection to 64 values, LayerNorm, and GELU.
3. Pass the ordered 64-dimensional visual features directly to the GRU; do not append command, probe-type, or time features.
4. One-layer unidirectional GRU with hidden size 64.
5. Linear projection of its final hidden state to an 8-dimensional clip embedding.

Record the two commanded 3D picker targets and grip flags, protocol ID, and timestamps in a separate reproducibility manifest. Keep these records and all privileged diagnostics out of the material encoder input loader. Version and hash the fixed command sequence so consistency across materials can be checked before collection.

The GRU is the temporal component. It reads ordered deformation and recovery observations; DINOv2 itself is a frame encoder. No explicit future-state prediction is used.

### Objective and training

Construct positive pairs from the same physical configuration using different probe types and independent appearances. Use configuration identity only to construct pairs.

Implement a VICReg-style objective directly on the 8-dimensional embeddings:

- Invariance: mean squared difference between paired embeddings.
- Variance: penalize collapsed dimensions across a batch.
- Covariance: penalize redundant off-diagonal covariance.

Use initial loss weights 25/25/1, a variance target of 1, and numerically stable variance/covariance computation. Treat these as configurable starting values, not validated settings. Do not add physical-parameter regression or fold-quality supervision to this stage.

Start with batches of 16 distinct source material configurations, AdamW with learning rate 0.001 and weight decay 0.0001, and a maximum of 100 epochs with early stopping. If fewer configurations are available in a debug run, handle the smaller batch explicitly and require at least two for covariance statistics.

Monitor training/validation pair agreement, per-dimension variance, covariance, and appearance sensitivity. Reject collapsed checkpoints even if paired agreement is excellent. Checkpoint selection must not use test material data.

After training, freeze all material encoder modules. Encode each of the two probe clips separately and average the embeddings to obtain one 8-dimensional material vector. If source repeats are used, sample one clip of each probe type per source training example; use a deterministic selection rule for validation/test. The deployment allowance is one clip per type.

Fit any downstream embedding normalization using source training embeddings only. Persist these statistics with the checkpoint.

## Folding trajectory family and executor

Represent a candidate fold by eight continuous values:

- Two shared three-dimensional control-point offsets: six values.
- Total motion duration: one value.
- A monotone timing-bias parameter: one value.

For each picker, construct a cubic Bézier path from its known grasp start `P0` to its known target `P3`. Set the interior control points to `P0 + (P3-P0)/3 + offset1` and `P0 + 2*(P3-P0)/3 + offset2`. Both pickers use the same offset values relative to their corresponding start-to-end paths.

At normalized wall-clock time `tau` in [0,1], use a bounded monotone timing warp. One concrete definition is:

```text
g(tau, b) = exp(b) * tau / (1 + (exp(b) - 1) * tau)
u = 6*g^5 - 15*g^4 + 10*g^3
position = cubic_bezier(P0, P1, P2, P3, u)
```

This preserves endpoints and smooth endpoint motion. Bound `b`, duration, and control offsets during the pilot. Check workspace limits, maximum speed, grasp validity, and trajectory feasibility before execution. Keep grasp/release rules and settling duration fixed across candidates.

Sample continuous source actions using bounded randomized or scrambled Sobol sampling. Use different samples across materials rather than training a discrete action-ID classifier. Include sensible anchor trajectories and ensure the corpus contains both poor and good outcomes.

At inference, score a reproducible set of 256 bounded continuous candidates with the learned predictor and execute the highest-scoring feasible candidate. Use identical candidate sets across matched methods for a given target/query condition. Include a source-selected safe anchor. Do not use simulator rollouts or hidden final states to rank candidates.

Scoring 256 candidates is 256 cheap neural predictions, not 256 physical attempts. The scripted executor translates the selected settings into low-level picker commands. No LLM learns the tool API, and no closed-loop cloth-state replanning occurs during the fold.

If the action family has no successful folds or is too broad for the pilot budget, simplify or narrow it before the main corpus. If valid candidates exist but the predictor selects failures, investigate data coverage and ranking/calibration rather than quietly replacing prediction with simulator search.

## Actual fold quality

Implement labels from privileged simulator geometry, separate from predictor inputs.

Match particles on the moving and stationary halves using known mesh topology. After release and the fixed settling period:

```text
pair_error = mean distance between corresponding particles on the two halves
stationary_error = mean displacement of stationary-half particles from their initial positions
quality = -(pair_error + 1.2 * stationary_error) / initial_cloth_width
```

This follows the structure of SoftGym's cloth-fold reward, with explicit width normalization. Verify the pinned source implementation and document any difference. Higher quality is better; values typically approach zero as geometric error decreases. Do not confuse this metric with SoftGym's separate normalized-performance field.

Also record:

- Pair alignment error and stationary-half displacement separately.
- Corner-to-target error.
- Coverage or footprint overlap with the intended folded footprint.
- A wrinkling/height-spread diagnostic if it can be implemented consistently.
- Actual success/failure using validation-fixed alignment, stationary-displacement, and footprint criteria.

Determine numeric success thresholds from inspected pilot/validation outcomes, then freeze them. Do not allow a collapsed heap or cloth dragged away from its target to count as a successful fold. Save representative final renders for audit. The predictor never receives the hidden geometry used to compute these labels.

## Stage B fold-quality predictor

Inputs:

- Frozen 8-dimensional material embedding.
- Frozen DINOv2 features of the pre-fold image.
- Eight normalized continuous trajectory parameters.

Architecture:

```text
initial image features -> trainable Linear(1920,64), LayerNorm, GELU
concatenate [image64, material8, action8] -> 80 values
Linear(80,128) -> ReLU
Linear(128,64) -> ReLU
Linear(64,1) -> predicted final quality
```

Train the image projection and MLP with mean squared error on executed source fold outcomes. Keep the material encoder and visual backbone frozen. Include unsuccessful attempts. Normalize actions and optionally quality using source training statistics, persist the transformation, and report metrics in the original quality units.

Start with AdamW, learning rate 0.001, weight decay 0.0001, batch size 32, maximum 100 epochs, and early stopping. Select using validation prediction error plus actual quality/ranking of selected trajectories. Weight convergence alone is not a stopping criterion.

Check prediction error, ranking of candidate outcomes where measured labels exist, and actual quality of selected actions. Optimizing the predicted score can exploit prediction errors; low average MSE does not guarantee good selected folds.

The model predicts a scalar outcome. Do not replace it with Diffusion Policy, which would require a different action-generation objective and training design.

## Core methods

Implement three methods using the same source folds, initial-image backbone, trajectory representation, predictor hidden widths, action candidate sets, and adaptation procedure:

1. **Learned probe representation:** the Stage A temporal encoder and frozen 8-dimensional material vector.
2. **Static image control:** no probe input; replace the material vector with a constant zero vector. Train the remaining predictor normally. This tests whether probe information helps beyond the pre-fold image.
3. **Pooled video control:** average frozen frame features across time and both probe clips, then train a small projection to 8 values jointly with the Stage B predictor. No GRU and no Stage A paired objective. Freeze the projection during target adaptation.

The pooled control sees the same probe frames and tests the learned representation against simpler video conditioning. It changes both temporal modeling and pretraining, so do not call it a pure temporal-order ablation.

Track a source-selected global fixed trajectory as a cheap task reference. Additional adaptive or privileged baselines are optional and clearly separated from the core results.

## Target practice and adaptation

For each held-out target material:

1. Acquire the fixed two-probe allowance and compute the material input for each method.
2. Evaluate k=0 without modifying model weights.
3. Provide two predetermined diverse support sequences, each containing five complete folds and actual outcomes. Share these physical episodes across methods and training seeds.
4. Evaluate k=2 and k=5 using nested prefixes of each support sequence.
5. For every query, reset to the canonical cloth state and select a trajectory using the corresponding adapted model.

Support episodes are scripted and independent of the model's recommendations. The core is not an active exploration or bandit experiment. Score/record every support attempt, including unsuccessful folds.

For adaptation, freeze all encoder modules, input projections, and predictor hidden layers. Update only the final linear layer and bias: 65 values for the 64-dimensional hidden state.

Fit ridge regression toward the source-trained output weights. Use the same normalized-label convention as Stage B. Include the bias in the regularized parameter vector unless a separately documented validation decision changes that choice.

```text
X = [frozen final hidden features, appended column of ones]
w0 = source output weights and bias
fit w to minimize ||Xw - y||^2 + lambda * ||w - w0||^2
```

Use a stable linear solve, preferably in float64; do not invert a matrix explicitly. The small-sample dual solve is appropriate. Choose regularization from a small predefined set on validation materials, with an equal tuning allowance for methods.

Start each budget from the same source checkpoint and its support prefix. Do not repeatedly adapt from a previous budget's already-adapted weights. At k=0 return exactly the source predictor.

Query outcomes are evaluation labels only. They cannot enter adaptation, later query selection, hyperparameter tuning, or other target materials. Restore source weights between materials. Preserve probe context for the material without treating it as extra training.

## Core evaluation and reporting

Use two independent training seeds initially. Use the same physical material split and data allowance across methods; record seeds and validation choices.

Primary outputs:

- Mean actual query quality versus practice budget 0/2/5.
- Success rate versus practice budget.
- Paired per-material differences between methods at each budget.
- Practice required to meet a predefined quality/success target, if reached within the observed budgets.
- Source probe/fold counts, interaction duration, and measured computational cost.

Quality versus practice is an ordinary performance curve, not quality divided by attempts. If a method does not reach the threshold within five attempts, report it as not reached within budget; do not extrapolate a convergence count. Coarse budgets do not identify the exact first successful attempt.

Show uncertainty over held-out materials and variation across model seeds/support sequences. Bootstrap paired material-level results, not frames or individual particles. Eight test materials constitute an exploratory course-scale study; avoid overstating precision or broad generality.

Save machine-readable per-query predictions, actions, actual component metrics, success, timing, model/checkpoint ID, material ID, support sequence, and budget. Include representative success and failure images. Distinguish all measured results from proposed budgets or synthetic wiring checks.

## Optional ablations

Run only after the core pipeline and evaluation are complete and the remaining budget is known:

- One probe versus both probes, with appropriate training/input handling and reported acquisition cost.
- Ordered versus shuffled RGB frames, or a matched trained mean-pooling encoder, to isolate temporal structure more directly. Shuffling only at inference is a sensitivity test, not an equally trained baseline.
- Correct versus shuffled material embeddings at evaluation, using the same predictor and candidate sets.
- Latent dimension 8 versus 16, keeping the rest fixed.
- Smaller nested source folding datasets, initially with a fixed disclosed probe corpus. Retrain each predictor and report that probe data are held constant; this measures folding-label efficiency, not unconditional total-data efficiency.

Do not run a full cross product of source fractions, latent dimensions, probe settings, practice budgets, and seeds. Prioritize the ablation that resolves the largest uncertainty in the core result.

## Optional external model comparison

Keep this disabled by default and separate from core completion. Do not label referenced papers as models that were evaluated. Named external systems require a working, documented compatible implementation before making comparative claims.

Candidate comparison families include an EDO-Net-style interaction-conditioned dynamics model and an AdaFold-style feedback planner. Verify their actual inputs, training procedure, action interface, and adaptation mechanism from the paper and implementation before choosing one. They are related systems; do not assume they are the current frontier or that a superficial reimplementation reproduces their published performance.

Three useful questions:

1. At matched physical experience, which method produces better actual folds?
2. To reach a matched quality threshold, how many probe/fold episodes and interaction seconds does each need?
3. At similar quality, what are training, adaptation, state-estimation, and planning costs?

Share underlying physical source episodes and target support episodes where compatible. A dynamics method may use intermediate observations/actions from an episode while our scorer uses its initial observation, trajectory parameters, and final outcome. Many transitions from one fold still constitute one physical fold, with duration and sensing reported separately.

Count our non-folding probes in acquisition cost. There is no fixed exchange rate between RGB frames, point clouds, force measurements, and simulator states. Declare sensing and privileged information separately from physical episode allowances.

For a complete-system comparison, preserve the external method's feedback/replanning capabilities. Do not force it into an open-loop selector and then claim to have compared with the native system. Report sensing frequency, planning time, and any task/interface changes.

Extra practice does not automatically define how an external method adapts. Specify whether it updates weights, infers context, or retains native within-fold feedback. If adding output-head adaptation to a method that did not use it originally, label it an adapted variant. A system that cannot use cross-episode practice may be a frozen reference, not an assumed improving practice curve.

Any claim of lower cost requires measurements. A simpler architecture and fewer predicted states do not, by themselves, prove lower total resource requirements or superior real-world performance.

## Resource management

- Benchmark the simulator before scheduling full collection, including the cost of target queries.
- Prefer fixed small meshes that preserve the task behavior; do not change mesh resolution mid-study.
- Keep solver settings and physical stepping consistent. Lower image resolution does not reduce cloth physics steps.
- Generate only required RGB frames and a limited set of diagnostic renders.
- Cache frozen backbone features and reuse them across epochs and method variants.
- Do not assume SoftGym supports efficiently vectorized parallel environments. Verify process/global-state behavior before parallel collection.
- Use a second GPU for independent collection/training/evaluation jobs only after memory, process isolation, and rendering are verified.
- Keep simulation and neural training separate when they compete for one GPU.
- Make collection resumable with immutable episode IDs and atomic writes. Validate partial outputs before resuming.
- Store actual configuration and hardware metadata with every run. Keep a cumulative ledger of episodes, physical seconds, rendered frames, feature extraction, training, adaptation, query selection, memory, and validation search.
- Report stand-alone pipeline cost and incremental cached-run cost separately.

## Required validation

Implement meaningful tests for:

- Trajectory endpoints, monotone timing, bounded duration, workspace/speed constraints, and synchronized picker execution.
- Fold metric correctness on known flat, ideally folded, translated, and collapsed synthetic geometries.
- Ridge adaptation against a trusted solve, finite outputs with few support examples, and exact source recovery at k=0.
- Train/validation/test configuration separation, privileged-field exclusion, and support/query isolation.
- Cache invalidation when backbone/preprocessing changes.
- Frozen encoder/backbone parameters receiving no gradients during Stage B and no hidden-layer changes during target adaptation.
- Data manifest integrity, missing frames, non-finite labels, and rejected invalid episodes.

Run a small end-to-end simulator smoke test before the main corpus: collect probes/folds, cache features, train tiny models, adapt on held-out fixtures/materials, execute selected folds, and produce result files. Label debug metrics as debug metrics. Synthetic tests do not substitute for a physical pilot.

## Implementation milestones

### Milestone 1

Working installation/configuration, simulator adapter, repeatable resets, both probes, bounded folding executor, validated reward, and a pilot report with measured throughput and representative renders.

### Milestone 2

Versioned dataset schema and splits, resumable collection, DINOv2 feature cache, small source corpus, and confirmed absence of split/appearance shortcuts.

### Milestone 3

Material encoder training with non-collapse diagnostics, frozen embeddings, and quality predictor training. Static and pooled controls use the same source fold corpus.

### Milestone 4

Target support/query harness, output-layer adaptation, reproducible candidate selection, complete 0/2/5 practice curves, and paired material-level analysis.

### Milestone 5

Clean README, exact run commands, pinned environment/checkpoints/configurations, resource ledger, results tables/figures, representative successes/failures, and a concise limitations statement. Add optional studies only if budget remains.

Expose documented CLI commands equivalent to `doctor`, `pilot`, `collect`, `validate-data`, `cache-features`, `train-encoder`, `train-predictor`, `evaluate`, and `summarize`. Support configuration files and explicit split/method/seed selection. Default expensive commands to the pilot configuration, with explicit main configuration selection required for full runs.

Start by inspecting the environment and implementing Milestone 1. Progress through the milestones without expanding the research scope. Do not fabricate measured performance or cluster compatibility, and do not silently alter the task when an implementation issue appears.

## Completion criteria

The core project is complete when:

- A fresh environment can reproduce the documented pilot and training/evaluation workflow.
- Both learning stages work with the stated freezing rules and no numeric physics supervision in the encoder.
- Actual held-out folding outcomes are available for the proposed model and two core controls.
- All methods use the shared practice protocol with no query leakage.
- Quality/success curves and measured resource accounting are generated from saved run records.
- Failure cases and limitations are documented, regardless of whether the hypothesis succeeds.

Core success does not require outperforming a named external model, producing real-robot results, or demonstrating universal material understanding.

## Primary references

- SoftGym paper: https://arxiv.org/abs/2011.07215
- SoftGym repository and setup: https://github.com/Xingyu-Lin/softgym
- SoftGym cloth folding implementation: https://github.com/Xingyu-Lin/softgym/blob/master/softgym/envs/cloth_fold.py
- DINOv2 official implementation and checkpoints: https://github.com/facebookresearch/dinov2
- VICReg: https://arxiv.org/abs/2105.04906
- EDO-Net: https://arxiv.org/abs/2209.08996
- AdaFold: https://arxiv.org/abs/2403.06210
- Estimating the Material Properties of Fabric from Video: https://people.csail.mit.edu/klbouman/materialproperties.html
- Diffusion Policy, architectural context only: https://diffusion-policy.cs.columbia.edu/
