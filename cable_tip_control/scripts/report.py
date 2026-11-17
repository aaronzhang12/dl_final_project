"""Regenerate the decision report from saved pilot result artifacts, without simulation."""
import json
from pathlib import Path
import numpy as np
ROOT=Path('cable_tip_control')


def main():
    res=ROOT/'results';summary=json.loads((res/'confirmation/summary.json').read_text());numerical=json.loads((res/'numerical/comparison.json').read_text());selection=json.loads((res/'development/selection.json').read_text())
    shared=summary['shared'];aware=summary['configuration_aware'];gain=summary['paired']['mean_gain_cm']
    accounting=[]
    for stage in ('setup','probes','development','numerical','confirmation'):
        ledger=json.loads((res/stage/'ledger.json').read_text());entries=ledger['episodes']
        accounting.append(dict(stage=stage,episodes=len(entries),complete=sum(e['state']=='complete' for e in entries),
            wall_seconds=sum(e['result']['wall_seconds'] for e in entries if 'result' in e)))
    counts='\n'.join(f"| {r['stage']} | {r['episodes']} | {r['wall_seconds']:.2f} |" for r in accounting)
    goals='\n'.join(f"| {g} | {shared['goal_means_cm'][g]:.3f} | {aware['goal_means_cm'][g]:.3f} | {shared['goal_means_cm'][g]-aware['goal_means_cm'][g]:+.3f} |" for g in range(3))
    cables='\n'.join(f"| {c} | {v:+.3f} |" for c,v in summary['paired']['cable_mean_gains_cm'].items())
    hitrows='\n'.join(f"| {100*r:g} cm | {100*shared['hit_rates'][str(r)]:.2f}% | {100*aware['hit_rates'][str(r)]:.2f}% |" for r in (.025,.05,.075))
    report=f'''# Cable-tip CPU pilot — decision: stop before learning

The target-conditioned shared sweep already hits the 5 cm disk on **81/81 fresh
cable/goal/start evaluations**. Configuration-aware selection also hits 81/81 and
reduces average closest-center distance by only **{gain:.4f} cm** (about .037 mm).
This reaches the handoff's shared-baseline stop condition. Do not generate a
learning corpus or train an encoder for this fixed setup.

## Fresh executed comparison

All choices were selected from three development starts per cable, then frozen
before the separate confirmation perturbations were executed. The reference is
configuration-aware, not a learned model and not an oracle selected on fresh labels.

| Method | Mean closest-center distance | Median |
|---|---:|---:|
| Target-specific shared sweep | {shared['mean_cm']:.4f} cm | {shared['median_cm']:.4f} cm |
| Configuration-aware choice | {aware['mean_cm']:.4f} cm | {aware['median_cm']:.4f} cm |

| Frozen hit radius | Shared | Configuration-aware |
|---|---:|---:|
{hitrows}

| Goal | Shared mean (cm) | Configuration-aware mean (cm) | Gain (cm) |
|---|---:|---:|---:|
{goals}

Shared actions are **A=.12 m, D=.25 s** for goals 0 and 1, and **A=.22 m,
D=.25 s** for goal 2, always added to the fixed .18 m common opening term.
Goal coordinates remain (.64,−.70), (.72,−.67), and (.78,−.60) m. No target or
scoring threshold was changed after inspecting cable-dependent winners.

There are 81 scored assignments per method (nine cables × three goals × three
fresh starts). Exact duplicate action/cable/start executions were reused:
**69 physical task rollouts support 162 method/goal assignments**, with 93 reused
assignments. This does not create 162 independent trials. Each rollout contains
all three goal labels, but each method receives credit only for its selected
candidate at that goal. See [assigned outcomes](confirmation/assigned.json) and
[paired comparisons](confirmation/paired.json).

The development-set gain was only
{selection['selected_development_shared_mean_cm']-selection['selected_development_oracle_mean_cm']:.3f} cm;
it shrank to {gain:.4f} cm on fresh starts. Fresh repeat-average gains were
−.041, +.129, and −.077 cm. Across 81 paired assignments there were 13 improvements,
11 degradations and 57 identical-action ties. The variation is reported across
nine calibration configurations; these are not held-out learning-test cables or
an independent random sample of real cable materials.

| Configuration | Mean fresh gain (cm) |
|---|---:|
{cables}

These gains are far below the handoff's approximately 2.5 cm planning benchmark.
The 2.5 cm hit-rate sensitivity favors configuration-aware selection by two of
81 evaluations, but the predeclared primary continuous-distance outcome shows
essentially no repeatable overall benefit. Do not change the target radius to
turn that secondary difference into the primary result.

## Simulator and validation

MuJoCo 3.2.7, CPU, 20 equal rigid cylindrical links, .85 m total length, .085 kg,
.006 m diameter, first link clamped, 19 passive planar y-axis hinges. Independent
hinge stiffnesses [.0012,.0024,.0048] N m/rad and damping [.00004,.00008,.00016]
N m s/rad form the nine configurations. These are effective model coefficients,
not real material names. Gravity is 9.81 m/s², implicitfast integration at .002 s.
The gripper is a simulated slider with position/velocity-compensated servo;
maximum task tracking error was .548 mm. Planarity is enforced kinematically.

The distal site is at the last cylinder's endpoint. The continuous piecewise-
linear judge clips segments to [.30,1.30] s and measures closest distance to the
virtual disk center; no collision target exists. Hits after the hand stops and
natural swing-back are correctly eligible. Seven tests cover between-sample
crossing, downward crossing after stop, stationary boundary, 5.1 cm near miss,
out-of-window events, partial-window clipping, middle-versus-tip distinction,
endpoint geometry, equilibrium and common command prefixes.

Actual integrated prefixes match across all nine actions in all **27 matched
start groups**. Opening PNG hashes also match across actions in all nine captured
repeat-0 groups. The closest opening-tip approach to any goal is .632 m, well
outside even the largest sensitivity disk. All complete target disks are beyond
the .50 m maximum nominal hand workspace.

The vertical hang is an exact equilibrium. Task starts apply a small ±3° bend at
the first free hinge with zero initial velocity; those perturbed starts are not
new static equilibria. Speed calibration scales time inside both anchored motion
phases by [.98,1.02], preserving the common prefix and the fixed .30 s decision.
Probe placement perturbations are independent from task starts. See the immutable
[perturbation table](../configs/perturbations.json) and [protocol](../PROTOCOL.md).

## Numerical sensitivity

Twenty-seven additional trajectories used .001 s: all nine actions for the
low/low, reference and high/high cables at development repeat 0. Across their 81
goal labels, mean absolute distance change is **{numerical['mean_absolute_difference_cm']:.3f} cm**,
maximum **{numerical['max_absolute_difference_cm']:.3f} cm**. Some aggressive swings are
numerically sensitive. Three of nine cable/goal best-action labels change; two
are small differences, while one has 1.984 cm fine-step regret.

For the selected shared actions, all nine audited cable/goal cases still hit at
.001 s, although one distance changes by 2.395 cm. This check supports the limited
finding that the shared recipe is useful, but does not validate every candidate
trajectory or prove simulation convergence. Numerical variation greatly exceeds
the tiny fresh adaptation gain. Solver settings were not retuned to improve a
method's apparent performance. Full [numerical comparison](numerical/comparison.json).

No self-collision, torsion, aerodynamic drag or extensibility is modeled. This is
a planar rigid-link feasibility model. No real-robot or real-cable generalization
claim follows from this result.

## RGB checks and actual replays

Clean side RGB is 960×720 at nominal 60 fps, with actual physics-step timestamps;
the larger resolution preserves the thin cable. The same blue cable, endpoint
marker and midpoint marker appear for every configuration. Coefficients, commands,
IDs, overlays and post-decision task frames are excluded from any proposed encoder
input. No encoder or outcome regressor was fitted in this pilot.

The fixed wiggle visibly bends and recovers: RGB tip spans .332–.377 m, with maximum
position-audit error 3.65 mm and no missing tip detections. In the opening, tip
movement spans only 2.4–20.7 mm; the weakest tip signal is comparable to its
2.7 mm audit error. Midpoint movement is clearer (16.9–36.4 mm versus at most
3.35 mm audit error). Deterministic matched-prefix PNGs reproduce exactly.
Visible motion is not proof of identifiable stiffness/damping or a useful embedding.
The comparison between separate-probe and opening representations was not trained,
because the action-headroom gate failed first.

Reviewed artifacts:

- [Development action/cable distance matrices](development/distance-matrices.png)
  and [fresh goal comparison](confirmation/goal-comparison.png).
- [Nine independent wiggle clips, sampled frames](probes/wiggles.png).
- [Clear hit replay](setup/hit-overlay.webp) and [near-miss replay](setup/near-overlay.webp),
  with eligible tip path, target disk and clock. Their closest distances to goal 1
  are .197 cm and 6.021 cm. The hit occurs at 1.227 s, after the hand stops; first
  5 cm entry is 1.206 s, distinct from closest approach.
- Same cable/goal/start under [D=.25](replays/k0-d0-development-k0-d0-0-A0.12-D0.25-overlay.webp)
  versus [D=.40](replays/k0-d0-development-k0-d0-0-A0.12-D0.40-overlay.webp), A=.12 m.
- Same goal/action on a [different cable](replays/k2-d2-development-k2-d2-0-A0.12-D0.25-overlay.webp).
  Cross-cable examples also have their logged independent start perturbations;
  they are not a pure coefficient-only causal comparison.

Replay generation restores saved qpos/qvel and checks the tip against its saved
position before rendering. It performs zero physics steps. Clean and overlaid
WebPs are separate. Orange paths and white targets are evaluation-only overlays.

## Accounting, costs and provenance

| Stage | Executed episodes | Summed episode wall seconds |
|---|---:|---:|
{counts}
| **Total** | **{sum(r['episodes'] for r in accounting)}** | **{sum(r['wall_seconds'] for r in accounting):.2f}** |

No experimental episode failed; no retries, neural training, GPU compute allocation
or Oscar jobs were used. Offscreen OpenGL rendering uses the local graphics API;
physics runs on CPU. Wall times above include each episode's selected capture,
scoring and output preparation; installation, tests, separate analysis, replay
rendering and final file writes are not included. They are not total session time.

One wiggle lasts 1.25 simulated seconds, tasks 1.30 s. Physical reset/settling and
inference costs were not measured; independent simulation resets do not establish
real-time preparation savings. A future study would need those costs and a
measured decision latency. No probe-amortization or opening-time-saving claim is made.

Setup/probes/development/numerical use source commit `9a3feca`; frozen confirmation
choices were committed in `152420f` before execution. Ledgers store plan/source
hashes, exact cases and reservations; manifests retain versions, resolved scene
hashes, timestamps, tracking validity and initial states. Raw per-step tip/joint
traces, clean RGB, scene XML and episode manifests remain in ignored `runs/`.
Compact outcomes, ledgers and reviewed replays are versioned here. Previous cloth,
pouring and parcel campaigns remain untouched. The optional IRP check was skipped
because no readily available local copy was found.

Regenerate this report, without rerunning simulation:

```sh
.venv/bin/python -m cable_tip_control.scripts.report
```

The pilot registry is closed at the shared-baseline stop gate. A positive result
was not forced by shrinking goals, changing the scoring window, enlarging the
parameter range or silently improving the model. **This tested setup does not
currently provide a defensible reason to train a cable representation for action
selection.**
'''
    (res/'report.md').write_text(report)
    (res/'accounting.json').write_text(json.dumps(accounting,indent=2)+'\n')
    print('Wrote',res/'report.md')

if __name__=='__main__':main()
