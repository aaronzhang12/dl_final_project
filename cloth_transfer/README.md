# Cloth transfer implementation

## Layout

```text
configs/             Reviewed pilot, main, and optional study plans
containers/          Simulation environment verification notes
scripts/             Legacy simulator setup and standalone visual demo
docs/                Team responsibilities and milestones
experiments/          Separate tracked configs, commands, and notes per study
src/cloth_transfer/  Shared implementation modules
tests/               Simulator-independent checks
data/                Ignored versioned datasets and feature caches
runs/                Ignored checkpoints, logs, and per-query records
results/             Compact reviewed tables, figures, and artifact ledger
```

## Available commands

From this directory, after `python -m pip install -e .`:

```bash
cloth-transfer doctor
cloth-transfer preview
cloth-transfer new-experiment --owner teammate --name lift-release-pilot
cloth-transfer new-experiment --owner teammate --name core-study --config configs/main.yaml
```

Experiment IDs contain UTC time, owner, study name, and a random suffix. Creation
copies the selected config and adds a notes template and provenance record. Outputs
belong in `runs/<experiment-id>/`. Pass `--project-root` when outside this directory
or the repository root. Creation never overwrites an existing experiment.

`doctor` reports local Python/platform and whether optional modules can be found;
it does not establish GPU, driver, rendering, or simulator compatibility.

Planned pipeline commands are `pilot`, `collect`, `validate-data`, `cache-features`,
`train-encoder`, `train-predictor`, `evaluate`, and `summarize`. They are deliberately
not exposed until implemented. Expensive commands must default to the pilot config
and accept explicit config/split/method/seed selection.

## Environments

The lightweight scaffold and trajectory preview have no runtime dependencies. Use a separate modern
learning environment for PyTorch, official DINOv2, NumPy, SciPy, PyYAML, and plotting.
Add and pin those dependencies after the GPU smoke test. See
[containers/README.md](containers/README.md) before implementing SoftGym integration.

`configs/sim_demo.json` drives the local geometry preview and real GPU visual demo.
See [the simulator guide](docs/SIMULATOR.md) for parameters, controls, and source findings.
Pilot/main YAML configs still describe study intent. Research ranges, camera, and
trajectory bounds remain uncalibrated. No physical results or target-cluster
compatibility have been established.
