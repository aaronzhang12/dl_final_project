# Four-cloth development pilot

The scores are settled fold IoU on four validation materials in a deterministic simulator. Each selectable motion was physically executed. The offline learners share all 144 source folds. Reported offline means also average three training seeds.

| Controller | Mean IoU |
|---|---:|
| shared | 0.6337 |
| source_best | 0.6741 |
| oracle | 0.7706 |
| scorer-video0-apex0 | 0.6741 |
| scorer-video1-apex0 | 0.6915 |
| q-video1-apex0 | 0.6915 |
| q-video1-apex1 | 0.6915 |
| q-video0-apex1 | 0.6741 |

| Source folds | Unique cloth/action combinations | Online actor | Scorer on the same folds |
|---:|---:|---:|---:|
| 32 | 27 | 0.6601 | 0.6567 |
| 64 | 50 | 0.6601 | 0.6567 |
| 128 | 80 | 0.6567 | 0.6741 |

The actor learned from freshly executed terminal rewards. The paired scorer was trained on the exact same observations and rewards. Only one on-policy training seed was run. The scorer commits at the opening and the actor can read the apex observation. The online comparison bundles a learning-rule difference with a feedback difference. The offline Q ablation isolates the apex observation.

Collecting the branch table took 5.4 wall-clock minutes for both source and validation with 32 CPU cores reserved. The 128 online folds and policy updates took 8.3 minutes with 16 CPU cores reserved. Decision times in the JSON start from cached DINOv2 features and precomputed geometry descriptors. A full deployment comparison also needs sensing, probe/reset time and comparable hardware.

Replaying all 36 validation paths on the online training node gave mean absolute IoU difference 0.0400 (maximum 0.1833). All policy comparisons above use the original common validation bank. The first learning allocation stopped before its first optimizer update when a source replay differed. It consumed 16 attempted source folds; they are outside the 128-update-data budget and count toward total experiment cost.
