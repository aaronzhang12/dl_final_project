# Can one release work for different cloths?

In our group's folding tests, one well-chosen motion often worked across several cloths. We wanted to see what happens when the robot has to match a particular drape. Imagine hanging a towel over a rail with a quarter of it on the far side. Could someone watch you do it, pick up a softer towel, and get the same result on the first try?

We tested this in SoftGym. Two grippers pick up the cloth, carry it over a rail, and let go. We measure how much cloth ends up on the far side after it settles. We call that share the *overhang*. A 50% overhang means about half the cloth is on each side.

Our first question was whether a robot could reproduce a demonstrated drape on its first attempt with a different cloth, given the materials' stiffnesses. We then tested how well the robot could choose a release from observations alone. On [eight new materials](experiments/rail-held-out/README.md), a single image taken during pickup reduced the average miss from 13.84 to 4.73 percentage points.

## 1. Copy the motion on a softer cloth

The firm cloth finished with 27.1% on the far side. We ran the exact same gripper commands on a softer cloth and got 15.0%. We then carried the soft cloth a little farther before letting go. That brought it to 21.7%.

We made that adjustment after seeing the first miss. This showed that changing the release could help. We still needed to see whether the same fix would work again. [Runs and replays](experiments/rail-copy-motion/README.md)

## 2. Move the cloth before pickup

We slid the flat cloth a little closer to or farther from the rail before the grippers picked it up. At each of four new starts, we repeated the firm demonstration, the soft copy, and the soft cloth with the farther release. Each copy was compared with the firm cloth at its own start.

The farther release helped clearly at two starts, barely changed one, and made one worse. In that last case, copying was already within 0.26 percentage points of the goal. The starting position mattered even though the cloth and the release adjustment stayed the same. [Results at all four starts](experiments/rail-start-positions/README.md)

## 3. Ask for a different drape

We made a second demonstration with roughly half the cloth over the rail. At the centered start, the firm cloth reached 54.2%. Copying on the soft cloth gave 31.2%. The farther release gave 52.1%. The adjustment helped at all three starts we tested for this goal.

We now had two things to ask the robot to do with the same cloth. The demonstration showed whether we wanted a short overhang or a near-even drape. [Both demonstrations and results](experiments/rail-two-goals/README.md)

## 4. Let a model choose where to release

We gave two small neural networks the same four pictures from each demonstration. One network also got two numbers, the bending stiffness of the cloth in the video and the bending stiffness of the cloth it would handle. Each network learned to predict how well four release distances would work. It picked one before the grippers moved. Stretch, mass, and shear stayed fixed.

We trained on four stiffness settings. We tested on two other settings, with two goals and three starts on each. The table shows how far each method missed the demonstrated overhang on average. A change from 50% to 45%, for example, is a miss of five percentage points.

| Method | Average miss | Missed hangs |
| --- | ---: | ---: |
| Copy the demonstrated motion | 9.33 points | 1 of 12 |
| Choose using the video | 8.02 points | 0 of 12 |
| Choose using the video and both stiffness values | 2.88 points | 0 of 12 |

For the 54.2% goal, both networks chose a farther release on the softer test cloth. On the firmer test cloth, the video-only network made that same choice and overshot to 66.7%. Given the stiffness values, the other network copied the release and landed at 52.1%. The difference was knowing when the original motion already worked.

This was a small test with familiar demonstration clips, two new target stiffnesses, and one training seed. Both fits raised an optimizer warning. We kept their original choices. [Model code](src/cloth_transfer/models/rail_policy.py) · [Full test and replays](experiments/rail-video-and-stiffness/README.md)

## The comparison with folding

Copying a demonstration is one simple strategy. Another is to use the training runs to find one good release for the short goal and one for the near-even goal. We tested those two defaults against the saved model on three new cloth stiffnesses. Across 18 tasks, the defaults missed by 8.12 percentage points on average. The model missed by 3.96. It came closer nine times, tied eight times, and did worse once. Knowing the stiffness helped the robot choose a release for these familiar goals on new cloths. [Fixed-release comparison and replays](experiments/rail-fixed-vs-model/README.md)

On the 0.70 cloth at the farthest starting position, the fixed release came closer for the short goal. For the near-even goal at that same start, the fixed release overshot and the model came within 0.2 percentage points. The experiment reports link to full replays in the local run folders.

## Do two videos of the target cloth help?

The first experiments established why release distance was worth learning. Changing it by hand improved some drapes. Giving a small model the known bending stiffness helped it decide when to make that change. We then asked what a robot could do when it had to work out how to release the cloth from observations alone.

We repeated Aaron's folding comparison on the rail. Both models saw a still image of the target cloth hanging from the grippers, received a goal of 27% or 54% overhang, and scored the same six releases. One model also saw videos of that target cloth being lifted and pulled. Both learned from measured drapes. Neither received the stiffness values. We trained on firm cloth and cloth that was soft in both stretch and bend. We validated on one cloth that was soft only in stretch and another that was soft only in bend.

The fixed release for each goal missed by 10.51 percentage points on average. The still-image model missed by 2.29 points with either training seed. Adding the two clips increased the miss to 3.94 and 3.54 points. The only choices that changed were for the short overhang on the bend-soft cloth. All chosen releases kept the cloth on the rail.

On these two validation cloths, choosing a release from the hanging still beat using one fixed release per goal. The two extra probe interactions did not improve the choice when we averaged their frame features. We used the same validation cloths to select checkpoints. The earlier stiffness pilot used different cloths and release options and answers a separate question. [Experiment, material settings, and code](experiments/rail-target-probes/README.md) · [Every model choice](experiments/rail-target-probes/results.json)

## Does that ranking hold on fresh cloths?

We froze the four trained predictors and both fixed releases, then tested eight previously unused combinations of stretch and bending stiffness within the original range. We scored 32 decisions per method (eight materials × two goals × two repeats). The still model picked the best of six releases 68.8% of the time, compared with 12.5% for the fixed rule. Adding the two clips reduced that share to 48.4% and increased the mean miss to 6.96 points. These figures average the two training seeds.

The fixed rule lost the hang twice on the same material. Both learned methods kept the cloth on the rail in every case. The comparison tests interpolation with the same camera, simulator and goals. [Test protocol and results by seed](experiments/rail-held-out/README.md) · [Individual choices](experiments/rail-held-out/results.json)
