# Would one path fold as well as a controller that watches and adjusts?

We repeated the half-fold on ten previously examined simulated materials. After release we measured the area where the two halves overlapped divided by the area covered by either half. Higher is better. AdaFold made 20 attempts per cloth using different random choices during planning. The two models fitted to recorded folds were each trained three times. The model learning through fresh practice folds was trained once.

| How the arm movement was chosen | Mean overlap after release |
|---|---:|
| Repeat the original path chosen in the earlier pilot | 0.7094 |
| Use one of nine paths, chosen using only training folds | 0.7834 |
| Use AdaFold to look again and choose each next movement | 0.7783 |
| Choose the full motion once using the lift video and starting observation | 0.7726 |
| Use past training folds to learn an initial choice and a second choice during folding | 0.7618 |
| Use a model that practiced 128 new folds during training | 0.7085 |
| Try all nine on each test cloth and report the best measured overlap | 0.8376 |

We chose the new single path using 144 training folds. It lifted the gripper 4 cm above the table and 6 cm to one side of the midpoint between the grasp and the goal. On the way down it curved back in the opposite direction by up to 3 cm relative to a straight descent. If we first look at how both methods performed on each test cloth, taking the better result gives 0.8461 with AdaFold on 3 of ten cloths. This uses the known average performance on each benchmark cloth. A robot facing a new cloth would have to make this choice before seeing either result.

All 10 starting-state hashes matched. Repeating the original single path changed overlap by 0.0103 on average in absolute value and at most 0.0523. The original shared motion averaged 0.7123. Hardware, feedback and motion families differ between systems. The experiment has not established head-to-head equivalence.

Two of the three models trained to choose a path from the video chose the same path on every test cloth. The model that practiced new folds also chose the same two movements for every cloth. A high average overlap can therefore come from learning one useful movement.
