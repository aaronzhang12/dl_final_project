# How much feedback does a cloth fold need?

Development pilot on the same simulator and half-fold. Use the existing 16 mixed-training cloth settings and four validation settings. The previous AdaFold evaluation stays on its original protocol.

Every method gets the shared corner lift and short opening. Pick one of three apexes, then one of three descents. A descent follows the original line or bows 3 cm left or right, with fixed pick and place endpoints. Action (0,0) follows the previously selected 4 cm high, 6 cm inward motion. Enumerate the 144 source and 36 validation combinations. Record settled IoU, action choices, opening and apex geometry summaries, starting-state fingerprints, simulator time and example renders. Simulated point summaries are privileged geometric inputs. The edge probe is RGB-only.

## Fixed comparisons

* Shared motion and best fixed motion averaged over all source settings.
* One-shot outcome scorer. Ordered, frozen DINOv2 edge-probe frames pass through a GRU with eight hidden units. An MLP receives that embedding, the opening observation, and both candidate choices. Execute the highest-scoring of nine complete folds.
* Two-stage offline fitted Q-learning. Use the same probe, options and physical training data. Train the last choice on settled IoU. Back up its largest predicted value to learn the first choice. At the apex the deployed policy sees the actual cloth. Drop the apex observation in an otherwise matched ablation.
* An on-policy actor learns directly from two sampled choices and the actual terminal simulated IoU, using a learned baseline for each phase. Give it 128 fresh source episodes in eight updates of 16 cloths. Evaluate its greedy actions at 0, 32, 64 and 128 episodes. Count episodes separately from the exhaustive corpus. This is a small single-training-seed pilot.

Report material means, decisions, within-library hindsight ceiling, training and decision time. The validation bank stores real outcomes for every permissible path. It permits exact lookup on these deterministic resets. The online actor receives rewards from newly executed training folds. No validation-time weight updates. Freeze methods and evaluate on newly sampled untouched settings for subsequent generalization claims. The old ten test cloths informed this new question.

[Original AdaFold](https://arxiv.org/html/2403.06210v2) · [Prior RL for dynamic cloth folding](https://arxiv.org/abs/2109.04771) · [Course guidelines](https://hackmd.io/qZT9xrVJRCeT8rEGRZaudA)
