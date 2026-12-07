# Table-edge placement: release sweep

Owner: nikolas. Status: run on Oscar on December 6, 2026. The decision rule was not met; see Results.

This is a second pickup-carry-release task for the rail pipeline. It asks the first question the [rail copy test](../rail-copy-motion/README.md) asked: does copying a firm cloth's motion onto a soft cloth give a different result, and does another release in the grid come closer?

## Task

A table replaces the rail. Its near edge is at x = 0.215, where the rail was. Its top is 0.20 high, 0.40 deep and 0.36 wide. The cloth is picked up by two corners with the existing hanging pickup. The grippers then carry it over the table, stop `release_offset_x` past the edge and 0.03 above the top, and let go. Part of the cloth lies on the table and the rest hangs off the edge.

The outcome is the share of settled particles resting on the table top. A run counts as staying on the table when at least 1% of particles rest there. Both come from `measure_table_drape` in the [scoring module](../../src/cloth_transfer/evaluation/rail.py), which reuses the rail's outcome record, so the collection, learning and comparison scripts work unchanged. A design selects the task with `"mode": "edge"`.

## Expectation, written before any run

SoftGym's cloth scene sets sliding friction to 0.75. On a flat top that predicts the cloth slides off once more than about 43% of it hangs, so the shortest releases may fall. A flat top holds the cloth by friction over a wide area, where the rail held it on a thin bar. Nikolas expects a smaller stiffness effect here than on the rail. The sweep tests that.

## Runs

Ten runs: bend stiffness 1.0 and 0.03, five releases from 0.14 to 0.28, centered start. The [collection script](../../scripts/collect_rail.py) combines the [base settings](config.yaml) and the [design](design.json).

On Oscar, from the `cloth_transfer` folder of a checkout with the simulator built:

```bash
sbatch scripts/oscar_collect.sbatch table-edge-release-sweep
```

On a workstation with its own launcher, as for the rail experiments:

```bash
python3 cloth_transfer/scripts/collect_rail.py cloth_transfer/experiments/table-edge-release-sweep
```

Then, in the learning environment, print the outcome table:

```bash
python3 cloth_transfer/scripts/show_rail.py cloth_transfer/experiments/table-edge-release-sweep
```

Watch at least the firm and soft replays at one release before trusting the numbers. The table position, release height and carry path are first guesses checked only for picker limits and clearance.

## Decision rule, set before running

Go on to the learning experiment if, for at least two releases where the firm cloth stays on, the soft cloth copying that release misses the firm share by 5 percentage points or more (or falls off) and another release in the grid comes closer. Otherwise record this as a task where copying is enough.

## Results

Oscar job 10178282, Quadro RTX 6000, one execution per condition, seed 0. All ten runs completed and released both corners; each took 6.5 to 8.7 seconds. An earlier job, 10178204, aborted at simulator start-up because the checkout path was too long for PyFlex; its one run folder is incomplete and is not counted.

Share of settled particles resting on the table top:

| Release | Firm (bend 1.0) | Soft (bend 0.03) | Soft minus firm |
| ---: | ---: | ---: | ---: |
| 0.140 | 50.00% | 45.83% | -4.17 points |
| 0.175 | 52.08% | 45.83% | -6.25 points |
| 0.210 | 45.83% | 43.75% | -2.08 points |
| 0.245 | 35.42% | 29.17% | -6.25 points |
| 0.280 | 0.00%, fell off | 0.00%, fell off | 0 |

One mesh row is 2.08 points, so the differences between cloths are one to three rows.

The rule was not met. Copying missed by 5 points or more at two releases (0.175 and 0.245), but at neither did another soft-cloth release come closer to the firm result.

The task as configured is also a poor test. The release distance barely controls the outcome: the three shortest releases, spanning 0.07, all leave 44% to 52% on the table, and a longer carry leaves less cloth on the table, not more. The replays show why. The carry holds the cloth taut between the grippers and the table edge, and within 0.05 seconds of release the cloth springs back toward the edge to about half its spread. At 0.280 it springs back far enough to slide off entirely. The outcome is set by that spring-back, which grows with carry distance because every carry takes the same 1.2 seconds.

## Interpretation

The pipeline works for a second task on Oscar from collection through scoring. This table motion does not give a usable placement task: there are no two distinct, stable goals to demonstrate, so the learning experiment was not started. A fair retry would need a carry that leaves the cloth slack at release, for example a slower carry or a table low enough that the cloth is laid down instead of dragged over the edge.

## Next step if a revised motion meets the rule

Create `table-edge-video-and-stiffness` from `configs/table_edge.json` and give it the rail design with the task and releases changed:

```json
{
  "mode": "edge",
  "starts": [-0.01, 0.0, 0.01],
  "recording": {"record_every": 50, "image_size": 128},
  "groups": [{"bends": [1.0, 0.03, 0.18, 0.6, 0.4], "releases": ["four releases chosen from this sweep"]}],
  "training_bends": [0.03, 0.18, 0.6, 1.0],
  "validation_bend": 0.4,
  "test_bends": [0.1, 0.8],
  "reference_bend": 1.0,
  "reference_releases": ["two of the four, with distinct firm outcomes"],
  "model_seed": 7
}
```

The sequence is then the same as for the rail: collect, `learn_rail.py train`, collect with `--frozen-test`, `learn_rail.py score-test`, and `compare_rail.py` for the fixed-release comparison.
