# Can a New Dog Learn New Tricks?

Four-person deep learning project: learn material representations from cloth probes
and select folding trajectories for unseen materials.

The authoritative design is [PROJECT_SPEC.md](PROJECT_SPEC.md). Implementation lives
in [cloth_transfer/](cloth_transfer/README.md); the specification stays at the root.

## Start here

For Jaron's rail-draping experiments, see the [rail report](cloth_transfer/RAIL-REPORT.MD) and the [32 decisions on eight held-out materials](cloth_transfer/experiments/rail-held-out/README.md).

**Current step:** [non-folding probe smoke tests](cloth_transfer/docs/PROBE_SMOKE.md)
in SoftGym only. We are validating lift-release and lateral pull-release before
folding control, model training, or larger pilot collection.

For the team's initial Git push, personal Oscar clones and first GPU access check,
follow [TEAM_ONBOARDING.md](cloth_transfer/docs/TEAM_ONBOARDING.md) in order.
The commands below are for your **local computer**, not a SoftGym installation on Oscar.

```bash
cd cloth_transfer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cloth-transfer doctor
cloth-transfer new-experiment --owner aaron --name pilot-reset-check
python -m unittest discover -s tests -v
```

The initial scaffold uses Python 3.9+ and the standard library. GPU learning and
legacy SoftGym environments are separate and still need verified dependency pins.
The simulator baseline includes a source-pinned adapter, candidate Linux/GPU setup,
visual demo runner, and local geometry preview. Two non-folding GPU probes passed
on Oscar; see the [measured smoke-test report](cloth_transfer/results/probe-smoke-8219255.md).
Training and evaluation are not implemented yet.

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

See [CONTRIBUTING.md](CONTRIBUTING.md) for branches, reviews, and experiment rules,
and [the team plan](cloth_transfer/docs/TEAM.md) for suggested workstreams.

Git remote: `https://github.com/aaronzhang12/dl_final_project.git`.
Create the first commit and push when the team has reviewed the scaffold:

```bash
git add .
git commit -m "Scaffold cloth transfer project"
git push -u origin main
```
