# One fixed release per goal versus the saved rail model

Jaron tested whether the model beats a release picked carefully on the training cloths. Both methods choose from 0.070, 0.105, 0.140, and 0.175. The fixed method knows which of the two goals was requested. The model sees the same four source frames as before and gets the source and target bending stiffness.

## How the choices were made

For each goal, we used the firm source clip at each of three starts. We measured how far each release missed that clip's overhang on four training cloths (bend 0.03, 0.18, 0.60, and 1.00). All twelve cases had equal weight. We chose the release with the lowest mean absolute error. An exact tie would go to fewer missed hangs, then to the smaller release. The firm training cloth was included, so copying the source on that cloth received zero error. The learned model kept the original pilot weights and its original training loss, which included a penalty for missed hangs.

| Goal | Fixed release | Average training miss | Runner-up |
| --- | ---: | ---: | --- |
| Short | 0.070 | 6.26 points | 0.105, with 6.43 points |
| Near-even | 0.175 | 9.24 points | 0.140, with 10.26 points |

For the short goal, the chosen release missed two training hangs and its runner-up missed none. This is why we report missed hangs alongside overhang error. [All training scores](../../runs/20261205T213432972041Z-jaron-rail-fixed-release-483b4dcb/fixed_training_scores.json)

We picked three new target bends before testing (0.06, 0.30, and 0.70). Each faced both goals from the same three familiar starts. We froze all choices before the target simulations. If the two methods chose the same release for the same cloth and start, they shared one execution. The model had one attempt per task. [Design](design.json) · [Frozen choices](../../runs/20261205T213432972041Z-jaron-rail-fixed-release-483b4dcb/test_choices.json)

## Fresh test results

| Target bend | Tasks | Fixed release, average miss | Model, average miss |
| --- | ---: | ---: | ---: |
| 0.06 | 6 | 6.4 points | 2.9 points |
| 0.30 | 6 | 9.0 points | 4.9 points |
| 0.70 | 6 | 8.9 points | 4.1 points |
| All three | 18 | 8.12 points | 3.96 points |

The model came closer on nine tasks. The methods chose the same release on eight. The fixed release came closer once. The fixed method missed one hang, and the model kept the cloth on the rail in all 18 cases. Every case, including the missed hang, counts toward average error. The short goal went from 8.17 to 3.95 points of error, and the near-even goal went from 8.07 to 3.96.

At the centered start on the 0.70 cloth, the near-even goal was 54.2%. The fixed release of 0.175 left [68.2% across](../../runs/20261205T213432972041Z-jaron-rail-fixed-release-483b4dcb/wsl-drape-20261205T214123464535306Z/index.html). The model chose 0.140 and left [52.1% across](../../runs/20261205T213432972041Z-jaron-rail-fixed-release-483b4dcb/wsl-drape-20261205T214114669037735Z/index.html). On that same cloth at the farthest start, the short goal favored the fixed release. It missed by 2.08 points and the model missed by 10.42.

The model reduced the average error by 4.16 percentage points. The gain held on average at each new stiffness. The targets span a range within the training stiffnesses, and all use a familiar start, source clip, and camera. Each chosen action ran once per condition. These limits matter when interpreting the 18 paired tasks. This comparison also leaves open how well a simple stiffness-based rule would do.

The 36 method decisions required 28 distinct rollouts. Each completed 642 steps, released the grippers, used the pilot's PyFlex binary hash, and matched the initial particle hash of its source. An interrupted runtime startup left an incomplete manifest with zero recorded commands. It received no score. [Per-task errors and replay IDs](../../runs/20261205T213432972041Z-jaron-rail-fixed-release-483b4dcb/test_scores.json) · [Baseline code](../../src/cloth_transfer/evaluation/fixed_release.py) · [Comparison driver](../../scripts/compare_rail.py)

## Reproduce

Run from the repository root in Ubuntu. The original [pilot](../rail-video-and-stiffness/README.md) supplies the saved model and source demonstrations. The freeze stage requires a fresh experiment output directory. The score stage reads the saved decisions and can be repeated.

```bash
exp=cloth_transfer/experiments/rail-fixed-vs-model
base=~/.local/share/cloth-rail-pilot
learn="$base/learning-env/bin/python"
export PYTHONPATH=cloth_transfer/src OPENBLAS_NUM_THREADS=1
"$learn" cloth_transfer/scripts/compare_rail.py "$exp" freeze
python3 cloth_transfer/scripts/collect_rail.py "$exp" --frozen-test
"$learn" cloth_transfer/scripts/compare_rail.py "$exp" score
```

The collector defaults to the original Docker launcher. That image was absent on this machine, so we ran the same locally compiled PyFlex binary directly in WSL on the RTX 5090. The fresh trials used seed 0, the original rail config and software rendering. The checkout was `jaron/cloth-rail-pilot` at `a9fd0ea` with local rail pilot and comparison code. The original source clips and fitted model were reused without changes.

To use this run's native setup, set `RAIL_NATIVE_PROJECT` to the staged Linux project (this run used `/tmp/rail.s3XDAB`) and `CLOTH_RAIL_LAUNCHER` to the absolute path of [native-wsl.sh](native-wsl.sh) before collection. To restage it, make a short directory with `mktemp -d /tmp/rail.XXXXXX`. Under it, hard-link a copy of `$base/mesa/cloth_transfer/external/softgym` at `external/softgym`, link `src` to the working project's source directory, copy the current `scripts/sim_demo.py`, and copy the original Linux mirror's `scripts/softgym.sh` and `containers/softgym.lock.json` in the same layout. Download the Ubuntu packages `libsm6` and `libice6` and unpack them under `display/` with `dpkg-deb -x`. PyFlex's legacy asset loader requires a short path.
