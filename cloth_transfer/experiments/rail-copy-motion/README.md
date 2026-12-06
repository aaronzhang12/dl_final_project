# First rail-draping comparison

Jaron's local feasibility pilot for [cross-material rail draping](../../../RAIL_DRAPING_OBJECTIVE.md).

## Hypothesis

A softer sheet may settle at a different overhang under identical gripper commands. Moving the release farther across the rail may bring its overhang closer to the source demonstration.

## Execution

The checkout was on `jaron/cloth-rail-pilot` at `a9fd0ea` with local pickup, capsule rail, camera and drape-runner changes. The existing WSL cloth-only PyFlex build was `1ffc5c33775f768390c80400eafd7e8597a06b47`. FleX used the RTX 5090 and Mesa rendered the images. Each run started a fresh simulator process with seed 0, the same 48 × 32 mesh, fixed camera, fixed rail and two seconds of settling after gripper retraction.

The [source configuration](config.yaml) is an exact JSON-format snapshot. For the first target run, copy it into the experiment's ignored output directory as `bend-soft.json` and change only `bend_stiffness` from 1.0 to 0.03. For the correction, copy that file to `bend-soft-adjusted.json` and change only `release_offset_x` from 0.07 to 0.105. The launcher mounts that directory at `/output`. The recorded manifests also contain the full resolved settings.

```bash
export CLOTH_EXPERIMENT_ID=20261130T183525114535Z-jaron-rail-drape-2978e341
~/.local/share/cloth-rail-pilot/run-demo drape
~/.local/share/cloth-rail-pilot/run-demo drape --config /output/bend-soft.json
~/.local/share/cloth-rail-pilot/run-demo drape --config /output/bend-soft-adjusted.json
```

## Results

| Run | Final cloth particles on far side | Gap from source | Lowest particle height |
|---|---:|---:|---:|
| [Source demonstration](../../runs/20261130T183525114535Z-jaron-rail-drape-2978e341/wsl-drape-20261130T183542710556648Z/index.html) | 27.1% | — | 0.0402 |
| [Soft cloth, copied motion](../../runs/20261130T183525114535Z-jaron-rail-drape-2978e341/wsl-drape-20261130T183611177157769Z/index.html) | 15.0% | 12.1 percentage points | 0.0050 |
| [Soft cloth, adjusted release](../../runs/20261130T183525114535Z-jaron-rail-drape-2978e341/wsl-drape-20261130T183649725132304Z/index.html) | 21.7% | 5.3 percentage points | 0.0133 |

All three runs released both corners. The source and copied-motion run logged identical gripper targets, grip commands and phases at all 642 steps. The far-side fraction counts final particle centers beyond the rail centerline. It approximates the share of sheet material across the rail on this uniform mesh. Hem length and final-image similarity would be separate measurements.

## Interpretation and next steps

Moving the release farther across reduced the gap in this one matched pair. The adjustment was chosen after seeing the target outcome, making it an exploratory check that a correction is possible. It is ineligible as a first-attempt prediction. Test fresh matched starts and a second reference overhang before choosing a model.
