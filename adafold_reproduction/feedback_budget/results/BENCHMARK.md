# Same-cloth comparison

Exploratory results on ten previously examined materials. Each cheap trajectory was physically executed. AdaFold means use 20 planner seeds per cloth. The scorer and offline Q results average three fitting seeds. The online actor uses one training seed.

| Controller | Mean settled IoU |
|---|---:|
| Original shared path (new execution) | 0.7094 |
| Best single path selected on source cloths | 0.7834 |
| Full AdaFold reproduction | 0.7783 |
| One-shot video scorer | 0.7726 |
| Two-decision offline Q policy | 0.7618 |
| Online actor after 128 training folds | 0.7085 |
| Best of nine per cloth in hindsight | 0.8376 |

The new fixed competitor was selected using only the 144 source outcomes. Its apex and descent indices are (0, 1). Retrospectively taking the better of this single motion and AdaFold yields 0.8461 with AdaFold on 3 of ten cloths. This uses the known average performance on each benchmark cloth. It describes potential for selective planning and does not evaluate a deployable selector.

All 10 starting-state hashes matched. Re-executing the original shared motion changed IoU by 0.0103 on average in absolute value and at most 0.0523. The original shared motion averaged 0.7123. Hardware, feedback and motion families differ between systems. The experiment has not established head-to-head equivalence.

The two middle comparisons benchmark inexpensive decision rules, using cached DINOv2 features and the simulator's opening geometry. Two of three scorer seeds selected a single source-best motion for every cloth. The actor selected the same pair for every cloth. The mean alone gives insufficient evidence of learned material adaptation.
