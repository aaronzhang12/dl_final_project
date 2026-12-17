# Does knowing where the robot will grasp help it choose the swing speed?

The first two recordings showed different pickups and different amounts of bunching during the lift. We chose the following analysis after watching those two recordings and before inspecting the remaining training outcomes.

On each training towel and starting fold, FlingBot chooses two points from the opening image. Each speed and the published controller receive those same points and the same small displacement of each gripper on each repeat. This lets us compare speeds while holding the pickup fixed. In the three fixed-speed conditions the lift height and hand-spacing rule are also shared.

For every saved start, express the two planned points as fractions of the width and height of the visible towel in the opening image. Zero is the left or top edge and one is the right or bottom edge. Along the longer side of that rectangle, call a pickup “near the same end” when both points fall in the outer third at the same end. Keep the exact coordinates as well. Use the planned points before the small test displacement, so the rule can make its choice before the robot moves.

Leave one training material out at a time, including both its starting folds and both repeats. Use average settled coverage on the other seven to choose a speed in three ways: one speed for all starts, one for each starting fold, and one for each pickup category. If a category is absent on those seven materials, use their overall best speed. Look up the measured outcome of each choice on the omitted material. Count unsuccessful grasps. Report the number of distinct saved starts in each combination of starting fold and pickup category. If location and starting fold coincide, these trials cannot tell us which accounts for a difference.

This is a training-data check with a shared lift and spread rule calibrated on all eight materials. Fresh-material testing is a separate phase. An actual test of choosing pickup locations would require executing alternative pairs on the same saved towel and starting fold. Timing and the subsequent motion would need to be matched for that comparison.

## Letting the motion template choose a pickup point

For a direct comparison on these two layouts, put one gripper 15% of the way in from a short edge of the visible towel. Put the other gripper either 15% or 65% of the way in from that same edge. Keep the hands at 20% and 80% of the visible width measured across that edge. On the tall starting fold, use the top edge. On the wide starting fold, use the right edge. These points can be located in the starting picture before the robot moves.

The proposed comparison would restore the same towel and fold for both pairs of points. Use the same small placement errors on each repeat, and keep swing speed, lift height, final distance between the hands and release motion fixed. The distance between the hands at pickup necessarily changes. Count any missed grasp and measure the area covered after release. This would measure the effect of moving one pickup point on the same towel. The current training flings supply pictures on which to mark both alternatives.
