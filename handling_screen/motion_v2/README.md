# Can a robot choose a better trajectory after watching an object move?

The previous opaque-package experiment predicted an internal contact force. This study gives the robot a destination and candidate motions, then measures where the object actually ends up. The strongest initial application is parking objects with nonprehensile pushes. A second application is laying an upright carton on its side. Grain probes reveal useful information about throughput, but practical dosing and scoop baselines are hard to beat.

All results come from local CPU simulations. Pushing uses PyBullet in 3-D. Carton reorientation and grain handling use Pymunk in a 2-D cross-section. A seed pair in a result table denotes two independently initialized neural models. The objects in the evaluation bank are new instances of the simulated families.

## Pushing to a requested pose

![Matched boxes with opposite internal ballast](parking.gif)

The forward model watches an off-center nudge and a tray pulse, embeds both clips in eight numbers, and takes a proposed fingertip offset, stroke length and duration as additional inputs. It predicts the final center displacement and heading. The robot ranks trajectories by distance to a requested pose. Goals enter only after the outcome model is trained. Circles and balls have position goals. Rectangles admit half-turn symmetry. Triangular and chamfered parcels have both position and orientation goals.

**Pooling** means applying the same learned visual encoder to each frame, then averaging its 48 feature values over time within each probe. The two summaries stay separate until concatenation. The ordered version uses the final state of a GRU. The static control gets the initial still from each probe. The endpoint control uses the initial and final feature vectors. The networks get external RGB only, with action parameters entering the outcome predictor. For scoring, the goal specifies which orientation symmetries matter and the object width sets the relative position–orientation scale.

The development bank has 280 objects and 30 push settings, with varied friction, lateral ballast, geometry and start perturbations. The transfer test has 120 new objects, 16 new combinations of offset, stroke and duration, and four goals spanning 90–125 mm of travel, lateral placement and rotation. Every candidate was physically simulated twice. A separate replay took each selected trajectory and ran it on two new perturbations for each object–goal pair. The feedback brake observes position and forward velocity at 30 Hz. Its lookahead was selected on an earlier bank. The reported replay uses the first learned seed.

| Selector in the fresh replay | Pose error, mm | Position error, mm | Reached tolerance |
|---|---:|---:|---:|
| Static | 50.5 | 45.0 | 12.9% |
| Static + feedback brake | 50.0 | 44.4 | 13.1% |
| Simple tracked motion features | 44.6 | 41.3 | 20.6% |
| Pooled probe video | 41.2 | 38.1 | 30.2% |
| Ordered probe video | 40.9 | 38.5 | 30.4% |
| Ordered video + feedback brake | **40.3** | **37.9** | **32.2%** |

Tolerance is 20 mm and, where orientation applies, 20 degrees. The paired 95% geometry-group bootstrap interval for the pose improvement with feedback on both selectors was 6.6–12.5 mm. These are modest absolute success rates. Weighted balls remained especially difficult, with roughly 98 mm of pose error even for the ordered controller. The brake is one practical feedback baseline. More capable closed-loop manipulation remains open.

**Does the representation actually contain object information?** A linear readout fit on source embeddings classified the hidden ballast side on 92.5–95.8% of unseen objects for ordered video and 60.0–60.8% for static stills. It identified low versus high friction on 86.7–89.2% versus 48.3–49.2%. These labels were used only by the diagnostic readout. Substituting a probe from the same exterior with opposite ballast raised mean pose error from 40.3–40.9 to 63.9–64.2 mm. In the independent transfer bank, fitting a common push to each matched exterior gave 47.7 mm on the other repeat. Object-specific choices gave 35.0 mm. About 79% of objects gained more than 5 mm in that diagnostic.

**How much order is needed?** Pooled video gave 40.6–41.3 mm on the transfer bank and the two endpoints alone gave 41.1–41.5 mm. The ordered model gave 40.3–40.9 mm. This is strong evidence that interaction helps selection. It leaves little evidence for a special advantage from recurrence on this particular bank. [Transfer results](transfer.json) · [Matched-object controls](twins.json) · [Embedding readout](latent.json) · [Fresh executions](replay.json)

### Short-reach release and material-specific motion

![Push and release on two matched exteriors](coast.gif)

I also tested a fixture where the fingertip can reach only 48–70 mm toward a 105 mm destination. Accelerate the fingertip, disengage, and let the object coast. Within each matched exterior, vary friction and normal contact compliance independently while holding ballast fixed. Use exactly matched perturbations across the four variants. Knowledge of friction reduced the repeat-transfer pose error from 44.2 to 34.5 mm. Adding compliance gave 32.4 mm. The action ranking really changes with surface conditions, although the learned selector was seed-sensitive. The shared push gave 63.2 mm, pooled video 49.1–58.9 and ordered video 55.1–62.2. This task assumes the reach limit is part of the physical workcell. [Release results](coast.json) · [Physics and simple-camera controls](coast-controls.json)

### A larger object population and nonuniform probes

A separate bank puts both direct pushes and short-release strokes on the same menu. It contains **400 source objects and 160 new evaluation objects**, each tested on 24 actions and two perturbations. Every four objects share an exterior. Hidden mass, lateral ballast, friction, contact stiffness and damping, rolling resistance and restitution vary continuously. Damping depends partly on mass and stiffness. Every shape can receive either motion family. Test strokes interpolate to new offsets, lengths and durations and the integration rate increases from 240 to 360 Hz. The original push bank and the mixed bank are separate experiments.

| Input to the outcome predictor | Pose error, mm | Reached tolerance |
|---|---:|---:|
| Static stills | 44.7 / 46.5 | 27.7 / 24.1% |
| Nudge only | 39.2 / 37.9 | 31.2 / 33.8% |
| Tray pulse only | 41.7 / 42.0 | 28.7 / 31.1% |
| Both, pooled video | 37.0 / 36.8 | 35.6 / 34.5% |
| Both, ordered video | **37.1 / 35.6** | **36.2 / 38.7%** |
| Both, tracked motion features | 36.0 / 37.1 | 38.9 / 37.3% |

The tracked-feature model gets a compact set of RGB centroid, velocity, extent and second-moment measurements. It is competitive on the mixed population. The ordered selector's error increased from 37.1 to 48.3 mm when it received the probe of another hidden variant of the same visible exterior. Ordinary open-loop physics and camera appearance are controlled in this simulation; these figures do not establish transfer to real packages.

A forward model that ranks motions by their predicted final pose sometimes chooses release when a direct push would have been more reliable. Restricting the ordered model to the direct candidates gave 33.6–34.8 mm, better than its unrestricted choice. The object-specific other-repeat reference achieves 26.8 mm. In the matched-exterior audit, the median object gained 3.4 mm from choosing independently and 41% gained more than 5 mm. The opportunity is concentrated in a subset of objects. [Continuous-property bank](mixed-transfer.json) · [Matched-exterior action headroom](headroom.json)

**Must all probes behave uniformly?** I separately tested two nudges per object with opposite signed contact offsets. One condition fixed their parameters. Another varied contact offset magnitude, duration and stroke length independently per object, with the fingertip visible. Training and evaluation used the corresponding probe distribution, the same downstream episodes, and no numeric probe commands. Ordered video with fixed nudges achieved 36.8–37.1 mm. With varied nudges it achieved 39.8–41.4 mm, versus 43.1–45.1 mm from the varied condition's starting stills. The robot can learn from nonuniform interactions, with a measurable cost here for ambiguity about the excitation. This comparison covers a bounded family of nudges. [Fixed paired probes](pair-fixed-transfer.json) · [Variable paired probes](pair-varied-transfer.json)

**Final independent cohort.** After seeing that unrestricted action ranking sometimes hurt, I generated another 100 objects and fit a goal-conditioned action scorer on the 400 source objects. It sees the RGB code, the action program, a randomly sampled goal, and the visible geometry's symmetry and width for scoring. It learns measured error directly. On the 100 new objects, full-menu static selection gave 40.2–41.8 mm and 26.8–29.4% success. Ordered selection gave 35.4–36.5 mm and 34.0–35.1% success. The previously frozen ordered forward model on the identical cohort gave 35.2 mm and 37.5% with the full menu. Giving that model direct pushes only gave **32.5 mm and 42.9%**. The additional release option remains hard to rank reliably. Full-menu improvement from observing motion survived a new cohort, while switching to direct quality prediction supplied no clear improvement over the forward model. [Final goal-selection test](goal-score.json) · [Mixed-bank example and counterexample](mixed.gif)

## Reorient a carton at a marked destination

![One-stroke and two-stroke carton placement](carton.gif)

A rigid outer carton stands on a shelf. Its hidden insert travels along an internal rail with a compliant mount and end limits. Exterior size, masses, insert height, rail travel, mount stiffness and floor friction vary. The probes are a brief shove and a rocking acceleration. The robot may choose fingertip height, stroke and duration. The visible goal is a center 120 mm away, either upright or on the carton's side. Success requires position within 20 mm and orientation within 20 degrees. Side placement accepts either side. The continuous pose metric combines horizontal error and orientation error in millimetres.

An early kinematic fingertip exhibited numerical failures in four fresh single-stroke cells, including impossible travel exceeding nine metres. Those original arrays and scores are preserved. The results below use a finite-mass, force-limited fingertip, with a full rerun on 160 source and 120 evaluation cartons. Replaying the affected cells at multiple timesteps eliminated the extreme displacements. In a separate 360 versus 720 Hz audit of 60 selected ordered actions, median position drift was 1.45 mm and the tip class agreed in all 60. The fresh bank had already been inspected during the numerical repair. It is a development benchmark.

| Goal and motion family | Static success | Pooled success | Ordered success |
|---|---:|---:|---:|
| Stay upright, one stroke | 70–71% | 76–79% | 77–79% |
| Lay down, one stroke | 23–25% | 32–34% | **43–44%** |
| Lay down, powered high stroke plus low finishing stroke | 61–62% | **66%** | **65%** |

For the single-stroke lay-down task, ordered selection reduced average endpoint miss from 38–40 mm to 18–22 mm. The shared stroke already kept 80% of cartons within tolerance on the upright task. A better mechanical skill improved lay-down success even with static information. In a combined test, the robot could give at most half of a batch the second stroke. When trained directly to select for pose success, ordered video reached 70–71%, pooled video 70–71% and static views 62–63%. Mean motion-and-settling time was about 1.20 s at this budget. The two probes add 1.6 s before resets. These results measure placement quality; whether that inspection cost pays off depends on reuse and the cost of a failed placement.

**What happens after the insert hits its stop?** Record the first step where insert travel reaches 98% of the rail limit, then predict the shell's horizontal motion from that step through the scoring deadline. About 89% of fresh candidate actions engaged an end stop. Conditional displacement prediction error was 49.7–49.8 mm from stills, 23.6–25.1 mm from pooled video and 23.9–24.8 mm from ordered video. The same exterior motion was predictive of tipping. On the direct lay-down readout, tip-probability Brier score fell from about .18 to .04. This is a predictive association with the visible endpoint.

**What actually changes the best stroke?** On matched twin replays, changing just the internal mount changed final tip class in 6.2% of candidate trials. Median absolute displacement change was 4.7 mm and the 90th percentile was 34.7 mm. Knowing floor friction supplied most of the object-specific selection gain. Cross-repeat pose error was 31.5 mm for exterior-specific selection, 21.8 mm when friction was also known, and 21.4 mm when both friction and mount were known. Describe this as contact-sensitive reorientation. A claim about detecting hazardous hidden loads would require different evidence. [Contact timing](after-contact.json) · [Single-stroke results](drive-laydown.json) · [Two-stroke results](drive-two-laydown.json) · [Skill choice](skill-choice.json) · [Numerical audit](resolution.json)

## Three grain probes, then a robot action

![Tap, rock and rake probes and a gate trajectory](feeder.gif)

Each of 224 settings received **all three** probes on independently initialized packings. The robot tapped the closed feeder, rocked it, and swept a rake down into and across the grain bed. The model could use any one probe, any pair, or all three. We trained on 144 settings and evaluated on 80 new settings at a finer timestep. Each target aperture or gate action used four new packings per setting. Errors here are percentage points of total grain mass.

| Ordered inputs | Throughput error across three openings, two seeds |
|---|---:|
| Tap | 19.9 / 19.8 |
| Rock | **12.8 / 12.8** |
| Rake | 18.6 / 18.6 |
| Tap + rock | 13.9 / 13.4 |
| Tap + rake | 19.1 / 16.7 |
| Rock + rake | 13.0 / 14.2 |
| Tap + rock + rake | 12.2 / 13.4 |

For all three clips, initial stills gave 16.9–17.5 points, pooled features 14.0–15.1 and shuffled clips 14.4–14.6. Rocking alone extracted most of the usable signal. Mandating three inspections for every batch has little empirical justification.

**Dosing.** Choose the actual slide-gate opening time and whether to shake, aiming for 40% or 70% delivered. There were eight precomputed programs. On matched fresh packings, the all-probe ordered policy missed by about 26–28 points. A controller sampling an idealized receiver load cell at 30 Hz and choosing when to close missed by **17.4 points**. Independent packings also made the best open-loop program unstable. This setup favors feedback. [Probe ablations](throughput.json) · [Dosing trajectories](feeder.json) · [Load-cell baseline](feedback-dose.json)

**A different application.** The same hopper clips were used to choose how far and how fast to tip a separate scoop, and its offset above a physical receiver. The goal was to maximize retained mass. A shared trajectory retained **85.9%** on new settings. Ordered selection retained **84.1–85.5%**. The probe identified grain behavior but added little to this transfer. [Scoop executions](scoop.gif) · [Scoop results](scoop.json)

## Reproduction and evaluation notes

Run from this directory in the parent experiment's pinned environment. The local NumPy banks and neural checkpoints are ignored by Git. The committed JSON files retain the outcomes and comparisons. All probe clips are generated separately from goal episodes. Selection sees no frames from the goal action. Descriptive bootstrap intervals resample entire exterior groups. The trials within a group and the two training seeds are not independent object samples.

```sh
python parking.py
python parking.py --transfer
python upright.py
python upright.py --start 400 --count 120 --output upright-fresh.npz
python two_stage.py
python compliant.py
python feeder.py
python scoop.py
python coast.py
python mixed.py
python mixed.py --fresh
python mixed.py --confirm
python free_probes.py
```

The first carton rig is retained for the numerical audit. The scientific carton results above use the force-limited drive. Generate the trajectory-selection, counterfactual and feedback reports with the following commands.

```sh
for task in parking upright laydown two-stage coast feeder scoop; do python score.py "$task"; done
python confirm_carton.py
python confirm_carton.py --bank drive --goal upright
python confirm_carton.py --bank drive --goal laydown
python confirm_carton.py --bank drive-two --goal laydown
python skill_choice.py
python twins.py
python resolution.py
python after_contact.py
python throughput.py
python feedback_dose.py
python coast_controls.py
python unseen.py
python unseen.py --mixed
python unseen.py --mixed --probes fixed
python unseen.py --mixed --probes varied
python headroom.py
python goal_score.py
python replay.py
python review.py
python extra_views.py
python mixed_view.py
```
