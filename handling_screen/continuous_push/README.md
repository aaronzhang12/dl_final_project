# One interaction before a continuous tabletop push

1. **Scoring 512 candidates did not improve first placement with the nudge model.** Its executed error was 35.07 mm with 64 candidates and 35.22 mm with 512. The paired change was 0.15 mm worse (95% interval 0.76 mm better to 0.92 mm worse). The learned shared scorer got **4.51 mm worse** [3.44, 5.34]. On eight diagnostic exteriors the larger bank offered a **3.52 mm** [2.65, 4.40] improvement when the apparent best pushes were re-executed.
2. **One nudge helped early. Ordinary practice caught up when the shared controller could keep its better menu.** At 0, 2 and 5 practices, nudge video beat the strongest validation-selected shared scorer searching 512 by **10.67, 7.93 and 2.88 mm**. When validation could also select the menu, it chose the empirical shared scorer over 64 each time. The nudge advantage became **5.83** [4.34, 7.54], **2.79** [1.64, 3.91] and **−2.58** [−3.48, −1.69] mm. Five practice pushes reversed the comparison.
3. **A filmed full push was more informative and more disruptive.** At zero additional practice, it reduced next-push error by **4.37 mm** [3.17, 5.49] relative to the nudge. Both cost one first contact. The full push took 0.79 s and displaced the object 134.25 mm on average. The nudge took 0.60 s and displaced it 40.36 mm. Across the twelve goals, crediting successes on either contact gave **33.2%** completion by contact two with full-push video and **20.6%** with nudge video. [Paired results](results.json) · [Shared-menu check](shared-check.json) · [Matched interaction video](one-interaction.mp4)

![Held-out placement error by practice budget and paired comparisons](placement.png)

## What happened on execution?

The table gives **executed final pose error in mm** on 40 fresh exteriors (160 builds). Each decision used the independent starting image, known goal and candidate commands. The shared scorer ignored RGB. The four filmed conditions used one recording per build across budgets. Motion summaries used three values measured from the same RGB clips. Heading error below excludes cylinders, whose score uses translation alone.

| Information before additional practice | 0 pushes | 2 pushes | 5 pushes | At 0: center error / heading error |
|---|---:|---:|---:|---:|
| Shared scorer, 512 | 45.90 | 43.79 | 38.50 | 38.46 mm / 45.57° |
| Initial image, 512 | 43.53 | 43.16 | 37.60 | 36.39 mm / 45.02° |
| Nudge video, 512 | 35.22 | 35.93 | 35.63 | 29.17 mm / 34.51° |
| Full-push video, 512 | **30.86** | **31.58** | **31.40** | 25.13 mm / 32.65° |
| Nudge RGB displacement and yaw, 512 | 35.94 | 35.58 | 35.85 | 29.33 mm / 37.70° |
| Full-push RGB displacement and yaw, 512 | 35.79 | 36.60 | 36.75 | 29.46 mm / 37.35° |
| Full push, one scalar goal error, 512 | 45.35 | 43.78 | 38.56 | 37.87 mm / 45.76° |
| Validation-selected shared scorer and menu, 64 | 41.05 | 38.72 | 33.05 | 32.45 mm / 48.81° |

Full-push video beat nudge video after two and five additional practices by **4.35** [3.24, 5.49] and **4.22** [3.12, 5.33] mm. At zero practice, full video gained **4.94 mm** [4.01, 5.87] over its RGB motion summary. Nudge video gained **0.72 mm** [−0.32, 1.96] over its summary. This experiment identifies useful information in the full clip. Its design does not isolate frame order. On the four original goals, zero-practice errors with 512 candidates were 36.99 mm for shared, 26.52 mm for nudge video and 23.29 mm for full video (see exact values in the tables). [Translation, heading, success, original goals and practice tables](TABLES.md)

## Available motions versus chosen motions

With zero practice the nudge model chose one of the 448 new commands in **93.6%** of cases. Those choices improved execution in 51.2% of cases where a new command won, with a mean **0.16 mm increase** in error. The shared model chose new commands 91.7% of the time and improved 40.1% of those cases, with a mean **4.92 mm increase**. After two and five practices the larger bank increased the nudge model's error by 1.02 and 1.07 mm. [Example improvement](candidate-winners.mp4) · [Example failure](failure.mp4)

On the eight diagnostic exteriors, taking the minimum of the measured 512 outcomes suggested **6.49 mm** of opportunity over 64. On independent re-execution the two build-specific winners scored **24.29 versus 20.77 mm**. On those *same* exteriors, the trained nudge and shared scorers obtained changes of **1.42 and 4.83 mm worse**, respectively. A separate shared controller allowed to rehearse all 512 commands on validation builds found a genuine shared improvement on fresh exteriors, **40.88 → 39.14 mm**, a paired **1.73 mm** [1.24, 2.22]. The larger bank contained better motions both for individual builds and across builds. The learned ranking missed them. [Shared diagnostic design](SHARED_DIAGNOSTIC.md) · [Measured endpoints](rollouts.csv.gz)

## Practice and interaction cost

The four smooth correction functions explained 77.0% of source residual variation on the reference grid before smoothing. All models used the same source-selected five-push sequence, nested at two, and the same validation-selected ridge penalty of 16. Only four coefficients changed on a target build. After five practices, the nudge model changed 65.7% of its decisions but its mean error increased by 0.40 mm (interval from 0.32 mm better to 1.16 mm worse). The fixed shared model changed 70.7% and improved by **7.40 mm** [6.30, 8.56].

On build 1 of exterior 71304, the nudge model initially predicted **15.95 / 22.62 mm** for commands 127 / 359. Five practice errors of 163.16, 179.83, 119.18, 171.51 and 23.40 mm gave coefficients **(0.55, 2.69, 7.58, 13.33)**. Predictions changed to **19.51 / 15.40 mm**, putting command 359 first and 127 fifth. The two pushes actually scored **18.86 / 15.00 mm** on the matched reset. This illustration is an individual improvement within a flat aggregate practice curve. [Practice replay](practice-winners.mp4) · [Initial predictions, practice residual inputs and all 512 ranked actions](ranking-examples.json.gz)

For the goal assigned to the standardized full push on development data, it succeeded immediately on **3.1%** of builds and reached **36.9%** by the second contact. Nudge video reached **0.0%** and **16.3%**, respectively. A separate policy that aimed its first shared push at *each actual requested goal* succeeded immediately 11.9% of the time across the twelve goals and reached 15.2% by two contacts using the first attempt's scalar error. This policy got a scalar update following a miss. The standardized video policies got the whole recording. Failures after contact two are censored.

Including the filmed interaction and scored placement, the 0/2/5 budgets cost 2/4/7 contacts. At zero practice the full and nudge policies used 1.71 and 1.52 s of scripted motion and hold, plus 0.25 s of simulated initial settling each. The simulator restores pose directly, so real repositioning travel time remains unknown. The nudge's measured advantage is lower disturbance and shorter duration. The full push's is better placement and greater two-contact success. [Time, cumulative displacement and count by budget](results.json)

## Development and scope

We retained the flat-bottomed generator, 0.25 kg mass, four friction/ballast builds, 360 Hz PyBullet dynamics and original pose metric. Each stroke varies fractional edge contact (−0.72 to +0.72 across the projected half-width), in-plane direction (±24°), length (85–155 mm) and duration (0.28–0.62 s). The fingertip starts outside the support plane and travels straight at mid-height. The primary twelve goals span roughly 57–147 mm forward, −56 to +58 mm sideways and −82° to +80° yaw. Each had a tolerance-reaching reference action for 41–94% of development builds on the coverage repeat. Goal difficulty varies by build.

An initial development audit found fingertip overlap on 23.8% of sampled starts. We retired that run and used fresh exteriors for the corrected experiment. All 4,096 corrected pilot strokes began with at least **3.00 mm clearance** and made contact. Build-specific choices gained **15.01 mm** on repeat against a leave-one-exterior-out shared action, compared with **5.87 mm** mean absolute repeat change. Opposite-load winners added 28.25 mm. For cylinder exterior 71001, transferring command 7 across ballast sides instead of choosing command 25 cost 30.41 mm on re-execution. Some pushes tipped a container (2.8% over 30° on development). They remain in the locked planar metric. The old 16 and new 64 action families yielded **43.63 versus 37.40 mm** with remeasured shared choices on these development goals. [Pilot](pilot.json) · [Development comparison](development.json) · [1080p pilot](pilot-interactions.mp4)

Training used 64 exteriors, four builds each, with the exact 64 references plus 64 build-specific continuous commands per build (32,768 pushes). Validation used 20 different exteriors. Neither weights nor ridge settings changed on the 40 confirmation exteriors. Results average the four builds, twelve goals and two common starts within each exterior. Intervals use 10,000 family-stratified paired bootstrap draws. They cover exterior sampling for one fitted model per condition, one candidate bank and one simulation environment. [Study protocol](PROTOCOL.md) · [Run instructions, code and raw data](REPRODUCE.md)
