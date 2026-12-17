# Can a New Dog Learn New Tricks?

We test whether observing a cloth during pickup, lifting or pulling helps a
model choose how to manipulate an unfamiliar material.

## Start here

- [Original SoftGym folding pilot](cloth_transfer/results/fold-pilot-v1-status.md) and [recorded fold](<Original fold - start to finish.png>). Four paths were tried on four material settings.
- [AdaFold half-fold reproduction and probe comparison](adafold_reproduction/results/TABLE.md), [nine-path comparison including reinforcement learning](adafold_reproduction/feedback_budget/results/BENCHMARK.md), and [gripper paths](adafold_reproduction/feedback_budget/results/nine-gripper-paths.png).
- [FlingBot and three swing speeds on matched starts](adafold_reproduction/towel/results/training-flings/README.md) and [pickup placement and swing follow-up](<Towel fling visuals/Pickup experiment/Pickup and swing results.md>). Each experiment recorded 128 flings. The [follow-up data](<Towel fling visuals/Pickup experiment/All 128 executions.csv>) and [side-by-side executions](<Towel fling visuals/Pickup experiment/Same towel and swing - two pickups.gif>) accompany the report.
- **Rail draping with DINOv2 and an MLP.** See the [training and validation procedure](cloth_transfer/experiments/rail-target-probes/README.md), [32 test decisions on eight held-out materials](cloth_transfer/experiments/rail-held-out/README.md) and [per-decision results](cloth_transfer/experiments/rail-held-out/results.json).
- **Rail draping with a pickup CNN.** See the [pickup network and baselines](cloth_transfer/experiments/rail-pickup-network/README.md). This experiment used four releases and 80 test decisions. The MLP experiment used six releases and a different test set.
- **Cloth throwing.** See the [throw-to-target experiment](cloth_transfer/experiments/throw_target/README.md) and [held-out scores](cloth_transfer/results/throw-study14/summary.json).

## Local checks

Run the following from the repository root with Python 3.9 or later. The unit
tests check the saved rail decisions without requiring a simulator. Tests that
need optional learning dependencies may be skipped.

```bash
cd cloth_transfer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cloth-transfer doctor
python -m unittest discover -s tests -v
cd ..
```

The experiment guides describe the separate learning and SoftGym environments.
Raw simulation runs, feature caches and trained checkpoints are local artifacts.

To see trajectory geometry on any machine, without installing dependencies:

```bash
PYTHONPATH=cloth_transfer/src python3 -m cloth_transfer preview
```

Open `cloth_transfer/runs/trajectory-preview.html`. For actual cloth deformation and
recorded replays, start with [the simulator guide](cloth_transfer/docs/SIMULATOR.md)
and [GPU setup instructions](cloth_transfer/containers/README.md).

**New to Oscar?** Follow the [step-by-step Mac-to-Oscar guide](cloth_transfer/docs/OSCAR_FIRST_RUN.md)
first. It labels where every command runs and explains SSH, GPU allocation, storage,
Apptainer, VS Code, and the remaining environment checks.

See [CONTRIBUTING.md](CONTRIBUTING.md) for branches, reviews, and experiment rules.
