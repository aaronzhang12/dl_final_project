# Four-cloth development pilot

We folded four development cloths and measured overlap after release. Overlap is the area covered by both halves divided by the area covered by either half. Higher is better. Each movement was executed in simulation. The models learning from existing measurements used the same 144 training folds, and their results average three independent training runs.

| Controller | Mean overlap after settling |
|---|---:|
| Original single path from the earlier pilot | 0.6337 |
| One of nine paths chosen on training cloths | 0.6741 |
| Try all nine paths on each evaluation cloth and report the best measured result | 0.7706 |
| Choose the whole path from the opening observation | 0.6741 |
| Choose the whole path with a video of the edge lift as well | 0.6915 |
| Choose twice, with the video available but no new observation at the highest point | 0.6915 |
| Choose twice, with the video and a new observation at the highest point | 0.6915 |
| Choose twice, with a new observation at the highest point and no edge-lift video | 0.6741 |

| Source folds | Unique cloth/action combinations | Online actor | Scorer on the same folds |
|---:|---:|---:|---:|
| 32 | 27 | 0.6601 | 0.6567 |
| 64 | 50 | 0.6601 | 0.6567 |
| 128 | 80 | 0.6567 | 0.6741 |

One model learned from the overlap measured after each new practice fold. A second model learned to score whole paths using the same observations and outcomes. We trained the first model once. It could look at the cloth again at the highest point, but the second model had to choose its entire path at the start. The table above also compares models trained on previously recorded folds, with and without that additional observation.

Collecting the branch table took 5.4 wall-clock minutes for both source and validation with 32 CPU cores reserved. The 128 online folds and policy updates took 8.3 minutes with 16 CPU cores reserved. Decision times in the JSON start from cached DINOv2 features and precomputed geometry descriptors. A full deployment comparison also needs sensing, probe/reset time and comparable hardware.

Replaying all 36 validation paths on the online training node gave mean absolute IoU difference 0.0400 (maximum 0.1833). All policy comparisons above use the original common validation bank. The first learning allocation stopped before its first optimizer update when a source replay differed. It consumed 16 attempted source folds; they are outside the 128-update-data budget and count toward total experiment cost.
