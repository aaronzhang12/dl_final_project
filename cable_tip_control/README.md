# Cable-tip control

CPU MuJoCo implementation of [the handoff](../CABLE_TIP_CONTROL_HANDOFF.md).
**Pilot complete; stop before learning.** The target-conditioned shared sweep and
configuration-aware choices both hit 81/81 fresh 5 cm targets; mean-distance gain
is only .0037 cm. See the [full report](results/report.md), outcome tables and replays.

The project is isolated from all earlier experiments. Physics is planar, the
first cable link is clamped, and the judge evaluates only the distal endpoint
using time-clipped segment distance. No trained models or learning dataset were
created. The three goals and nine actions were never changed during this pilot.

## Environment and checks

From the repository root, Python 3.9+ with the pinned requirements:

```sh
python -m pip install -r cable_tip_control/requirements.txt
python -m unittest discover -s cable_tip_control/tests -v
python -m cable_tip_control.scripts.report
```

MuJoCo's macOS offscreen CGL context needs access to CoreGraphics. The initial
sandbox-only render test could not connect; granting access fixed the renderer
without changing physics. No visible GUI or Oscar connection is required.
See [MuJoCo modeling](https://mujoco.readthedocs.io/en/3.2.7/modeling.html) and
[Python bindings](https://mujoco.readthedocs.io/en/3.2.7/python.html).

## Recorded workflow

`python -m cable_tip_control.runner --plan cable_tip_control/configs/<stage>.json`
executed `setup`, `probes`, `development`, `numerical`, and `confirmation`.
The registry is now closed; do not delete it to bypass the stop decision.
A fresh reproduction needs an explicit new run workspace/authorization, preserving
these immutable outputs. There are no automatic retries or budget extensions.

The runner uses an exclusive process lock, stage caps, write-ahead reservations,
stable IDs, immutable source/plan hashes and manifest hashes on resume. Raw data
are ignored under `runs/`; report artifacts are under `results/`. Preserve failed
or interrupted entries and diagnose them before any separately approved recovery.

Analysis commands (require raw saved run artifacts where relevant):

```sh
python -m cable_tip_control.scripts.review setup
python -m cable_tip_control.scripts.review probes
python -m cable_tip_control.scripts.analyze select
python -m cable_tip_control.scripts.analyze numerical
python -m cable_tip_control.scripts.analyze evaluate
python -m cable_tip_control.scripts.plots
python -m cable_tip_control.scripts.report
```

`analyze select` reconstructs the development-only frozen choice plan and refuses
to replace a differing existing plan. No fresh labels enter choice selection.
`render_saved` creates clean/overlay replay pairs from saved states, checks the
restored tip position and performs zero physics steps. Example:

```sh
python -m cable_tip_control.scripts.render_saved development k0-d0-development-k0-d0-0-A0.12-D0.25 --goal 0
```

Full episode/goal tables, action matrices, paired evaluation assignments, numerical
checks and resource accounting are linked in the report. The simulation omits
self-collision, torsion, extensibility and air drag; no real-cable or generic
material-learning claim is made.
