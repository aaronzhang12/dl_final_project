# Cloth material learning project: experiment history and research-direction handoff

Updated November 13, 2026. Prepared for an outside advisor or another ChatGPT session.
This document is self-contained: repository paths at the end are optional supporting
sources, not prerequisites for understanding the findings.

## 1. Why we want outside advice

We are four teammates building a deep learning final project around cloth simulation.
We have working simulation, standardized visual probes, recording/review tools, and
initial learning infrastructure. We have spent considerable effort trying to find a
cloth manipulation task where knowing the material meaningfully changes the best
action. Several coarse grids initially looked promising, but a stronger shared
trajectory often worked almost as well across all materials.

The latest result is a modest, repeat-supported timing effect, not a decisive
material-adaptation benchmark. We are deciding whether to finish a conservative
version of the original project, change the learning objective while reusing the
infrastructure, or pursue another cloth-related research direction. We want an
honest, practically motivated project, not a contrived task engineered to make a
GRU win. Please critique the premise as well as suggest alternatives.

## 2. Original goal and intended learning pipeline

Working title: “Can a New Dog Learn New Tricks.”

Research question: can a compact representation learned from non-folding cloth
interactions help select folding trajectories for an unseen material, and reduce
how many target-material practice folds are needed?

The robot already has a parameterized manipulation skill. We select its parameters;
we are not learning arbitrary robot control, grasp selection, or a general policy.
The intended deployment is open loop during the fold.

Intended pipeline:

1. Execute two fixed probes on a material: lift-release and lateral pull-release.
2. Feed ordered cloth-only RGB frames through frozen official DINOv2 ViT-S/14.
3. Frame representation: CLS plus a pooled 2×2 patch grid, totaling 1,920 features.
4. Project to 64 dimensions; use a one-layer 64-hidden-unit GRU and an 8D output.
5. Train paired pull/lift embeddings from the same material using VICReg-style
   agreement, variance and covariance losses (initial weights 25/25/1).
6. Freeze that material encoder. An MLP uses its embedding, an initial-image
   representation, and candidate trajectory parameters to predict final fold quality.
7. Choose the predicted best complete trajectory and execute it.
8. Eventually compare zero-shot selection and adaptation after 2 or 5 shared
   practice folds, updating only a final predictor layer.

Positive pairs encourage agreement across probe types; variance/covariance terms
oppose collapse and redundant dimensions. This does not guarantee physically
independent latent factors, identifiable material constants, or useful control.

Planned baselines: best shared fixed trajectory, informative initial-image-only
predictor, pooled-video predictor, and eventually simple probe statistics/rules.
The static baseline must not be deliberately weakened: a hanging image can contain
material cues, whereas flat images of identical geometry can look nearly identical.

The original main-data plan was 24 training, 6 validation, and 8 test material
configurations, roughly 1,300–1,500 folding episodes plus 196 probe clips. That main
corpus has NOT been collected. No final held-out test evaluation has happened.

## 3. Simulator, physical scope, and practical capabilities

- SoftGym/PyFlex on NVIDIA FleX; pinned SoftGym revision
  `bb383f64cd488062587714abbae38f27ed9f2457`.
- Brown Oscar Slurm GPU cluster; local development and Git, immutable remote
  execution snapshots, Apptainer container. Separate legacy simulation and modern
  learning environments. Simulation is operational; setup is no longer the bottleneck.
- One rectangular 48×32-particle cloth, spacing .00625, canonical width approximately
  .29375 simulation coordinates; total configured mass .5.
- Fixed timestep .01 seconds, 4 substeps and 30 solver iterations in the pinned scene.
- Two scripted picker tools grasp known corners. Targets become bounded per-step
  displacements, maximum .01 per axis. Both pickers move; these are not force-controlled
  grippers. The current interface is not a validated multilayer cloth grasp.
- Smooth precomputed trajectories, known endpoints, release, then fixed settling.
  The original flat-fold family used Bézier offsets, duration and a timing bias.
- No online cloth-feedback replanning, contact-triggered phase switch, or reset
  halfway through a manipulation. Geometry is available for setup/diagnostics/labels.
- Cloth-only RGB excludes visible picker spheres, their shadows, and floor; a separate
  debug view shows pickers/floor. Commands and geometry are recorded, not encoder inputs.
- Probe images are 480×480. Recent task review composites have synchronized top/side
  views plus labels and a command schematic; these annotated composites are not model inputs.
- Offline HTML viewers support playback, scrubbing, comparisons, phase labels, and final frames.

Stiffness order is **stretch, bend, shear**. These are simulator coefficients, not
measured Young's moduli or calibrated fabric identities. We have not validated a
real-fabric correspondence or physical SI calibration; numerical scene coordinates
alone should not be presented as measured real-cloth dimensions/properties.

Early calibration varied all three stiffness coefficients. Later folding studies
fixed shear at .9 and used the same four temporary calibration materials:

| Name | Stretch | Bend | Shear |
| --- | ---: | ---: | ---: |
| firm | .8 | 1 | .9 |
| bend_soft | .8 | .03 | .9 |
| stretch_soft | .2 | 1 | .9 |
| both_soft | .2 | .03 | .9 |

Mass, mesh, gravity/environment, damping/friction/solver, and appearance protocol
were not swept in the recent task studies. No aerodynamic or plastic-deformation
extension was implemented. The user noticed rubber-like recoil and quick settling;
we should not claim these settings span realistic fabric behavior. Varying stiffness
alone has not yielded permanent stretching or a broad validated fabric distribution.

## 4. Metrics and what “oracle” means here

For the folding studies, quality is:

    Q = -(mean corresponding-particle pair error
          + 1.2 × mean stationary-half displacement) / canonical cloth width

Higher/closer to zero is better. The pair/stationary construction follows the
SoftGym fold reward, with project width normalization and custom task protocols.
It is NOT a success percentage. No validated binary-success threshold exists.

We also inspect corner error, target-placement error, footprint IoU, height/shape,
and actual renders. These sometimes disagree: a curled or displaced fold may
improve one metric without being better in every practical sense. Hanging laydown
uses a different target-distance metric; raw Q values across task families are
not directly comparable.

“Oracle” has meant choosing the best measured candidate for each material from a
small finite grid. It is not an optimal controller, a global upper bound, or a
learned result. A hindsight oracle selected and scored on the same outcomes is
optimistic. Recent analyses instead choose shared/per-material candidates using
repeat 0 and score on repeat 1, then reverse. This is repeat transfer on the SAME
calibration materials, not unseen-material generalization or statistical significance.

## 5. What we tried, in chronological order

### A. Installation, basic probes, and observation cleanup

Initially built a shareable repository and cluster workflow, then verified headless
SoftGym rendering, resets, intended grasps, release, and recorded commands.

Two standard non-folding probes work: lift-release and lateral pull-release. Commands
are identical across materials and recorded for reproducibility; they do not enter
the material encoder. Separate cloth-only and controller-visible recordings address
the concern that the model could read robot behavior rather than cloth response.

The initial window was 3.22 seconds with 32 model frames (roughly 10 fps), plus
higher-rate diagnostic recordings. Much of the tail was uninformative. We shortened
future collection to **32 frames over 1.8 seconds**, with fixed timestamps for every
material. Old recordings remain versioned separately; frame-rate ablation is only
an idea, not a completed study. Physics always advances at 100 Hz.

### B. Material/probe calibration

Initial one-factor examples included baseline [.8,1,.9], bend .1/.01, stretch .1,
shear .1, soft combined [.1,.01,.1], stiff combined [1,1,1], and a repeated baseline.
Then a second screen tested intermediate mixed coefficients and controls.

Observed differences: how much cloth leaves the table, curvature during lift,
wrinkles/folds after release, and recovery. Pull differences were often subtler.
The user judged visible differentiation sufficient to continue, despite some near-
identical cases and persistent elastic-looking behavior.

The successful second screen had 16 probe episodes. Mean particle distance from
baseline over particles/times was .041925 for mixed-soft lift versus .000873 for
baseline-repeat lift; pull was .009661 versus .000011. These are privileged
geometry diagnostics, NOT proof of RGB learnability. Repeated baseline lift was
not exactly identical (peak mean difference .004883), so small differences need caution.

A calibration crash initially looked like a possible memory problem. It was a
legacy PyFlex asset-path buffer overflow with long snapshot paths. Binding the
unchanged source at `/softgym` fixed it. The repaired run used only about 1.51 GiB
resident memory despite requesting 32 GiB. This was infrastructure, not physics evidence.

### C. Ordinary flat half-fold pilot

Four materials × four paths: 16 valid folds after a launcher repair. Paths varied
arc height and duration. **medium_slow won for every material**, so hindsight
material-selection benefit was zero. Baseline folds already looked reasonably good.

Concern: moving known corners to their known counterparts may make this task too
geometrically constrained to need material information.

### D. Broader flat-fold trajectory diagnostic

Four materials × eight paths × two repeats: 64 valid folds.
Best shared remained medium_slow. A forward-shifted arc helped the two bending-soft
materials and hurt firm/stretch-soft. Gains over shared were approximately:

- bend_soft: +.00778 Q.
- both_soft: +.01144 Q.
- firm: no benefit; stretch_soft essentially tied (+.00004).

Only both_soft cleared that study's practical/repeat-variation criterion. Actual
renders showed modest alignment changes, not large success/failure differences.
We did not establish that this small opportunity justified a learned material encoder.

### E. Seven-task exploration

224 grid episodes plus 14 smoke episodes; 238 runtime-valid records across six jobs.
These were custom protocols on the ClothFold scene, not seven stock benchmarks.

| Task | What happened | Limitation/takeaway |
| --- | --- | --- |
| Hanging laydown to target | Direct placement preferred by firm/stretch-soft; raised release preferred by bending-soft materials. | Clearest early tradeoff, but target accuracy matters; a universal intermediate release was not ruled out. |
| Raised-release fold | Small +.04 release helped bend_soft/both_soft, hurt firm; +.10 usually worse. | Useful dimension, but baseline folding still looked good. |
| Disturbed-start folding | Some differing path preferences. | Settled initial geometry itself varies with material; static-image baseline could explain much. |
| Faster flat fold | Shared slow path generally best. | Weak evidence for material adaptation in that family. |
| Spreading compressed cloth | Table pull best for all materials; some residual wrinkles. | Difficult outcomes alone did not create useful action-choice variation. |
| Hanging fold | Sweep best for every material; many candidates spread/invert rather than half-fold. | Inadequate action family, not evidence that embeddings would solve it. |
| Second fold | Low arc best everywhere; all 32 grid cases had intended-corner grasp mismatches. | Single-particle/multilayer interface problem; do not interpret as a valid material-learning benchmark. |

Hanging laydown quantitative example: direct versus raised release Q was -.00291
versus -.07264 for firm, -.05512 versus -.02474 for bend_soft, -.00724 versus
-.06778 for stretch_soft, and -.07295 versus -.01177 for both_soft. Raised release
flattened soft cloth but shifted firm cloth off target. Material-specific gain
for both_soft was .06118. If placement does not matter, the tradeoff is weaker.

### F. Continuous laydown-then-fold, v1

Designed a clearer two-phase manipulation: start hanging, lower/move outward to a
waypoint to establish partial table support, then reverse and fold over. “Support”
is an intended mechanical effect, not a feedback gate or requirement that the cloth
first becomes flat. Both phases are precomputed; there is no intermediate reset.

24 episodes: four materials × six paths, one repeat. Recognizable folds appeared,
with different preferred paths. Mean hindsight gain over the shared center_high
was .03087. Firm favored retreat_low; bending-soft materials favored center_high;
stretch_soft favored center_mid. Soft cloth still curled/wrinkled; metrics disagreed.

This looked promising, but we then found a setup issue: at hanging height .35,
the soft-bending cloth's free edge already touched the table before task motion.
Firm/stretch-soft were still above the surface. Therefore differences were partly
about initial contact, not just response to the fold.

### G. Layfold v2: higher pickup and outward-motion refinement

64 episodes: four materials × eight paths × two repeats. Retained two old .35-height
controls and added six paths at .42, varying outward displacement, transition height,
laydown timing and curvature. In the full grid, best actions differed, but initial
height also differed. Restricting to the six common-.42-height paths made
**outward_mid best for all four materials**.

This prompted discussion about fair observations and task definition. We settled on
a common fully suspended start. A predictor cannot be given a candidate-specific
post-action image and use it as if it were available before choosing that action.
Probe state resets before the task; an informative hanging image is a legitimate
static baseline. For later screens, .42 pickup is fixed, not a learned height choice.

### H. First actual DINOv2 / predictor / GRU debug run

Collected eight matched probes (two per material), then reused 48 existing folds
from the six common-height paths. Two training materials and two validation materials,
two appearance contexts, two random seeds. This was intentionally tiny debug data.

Real frozen DINOv2 extraction worked. Image-only and pooled-video quality predictors
trained and both selected outward_mid in every validation context, exactly matching
the shared fixed controller. Mean measured Q was -.213576; no adaptation benefit.
These were offline choices of existing outcomes, not newly executed learned folds.
Validation MSEs: image-only .001751/.001349; pooled-video .001999/.002002.

Both GRU Stage A seeds failed the predeclared non-collapse/variance gate. Maximum
minimum per-dimension validation std was .01803/.01200, below .1. No eligible GRU
checkpoint; downstream GRU predictors were skipped. This means inadequate variation
in at least one dimension, not necessarily every dimension being identical.
Two training materials are insufficient to judge the intended 8D representation
fairly. This is NOT evidence that GRUs generally cannot learn cloth dynamics.

An earlier learning job failed because the pinned DINOv2 source required Python 3.10+
annotation support. A Python 3.11 environment repaired it; it was not a model failure.
No adequate-scale representation study, final test set, or 2/5-shot adaptation was run.

### I. Fixed-suspension layfold v3

32 episodes: four materials × centered/outward position × low/mid transition height
× two repeats. Every trial used .42 pickup, 2-second lift, 1-second hanging hold,
3-second laydown+fold, fixed release/settling. All particles were clear at task start.

Best shared became outward low. Mean hindsight gain from material-specific paths
was only .008002. Firm consistently preferred centered low, improving Q by about
.03059, but the visual difference was small. Bend_soft strongly preferred outward
low, already the shared choice. Other preferences were unstable.

Repeat-transfer gains were -.01114 and +.00773. Thus a real preference reversal
existed, but little robust aggregate advantage over a strong shared controller.

### J. Speed screen: 1.2, 2, and 3 seconds, both low paths

48 episodes, job 9024127, 11m36s, RTX 3090. Same spatial paths, different execution
times divided equally between laydown and fold. This changes actual speed and
acceleration along the path, not video playback or physics timestep. Pickup/hold/
settling remain fixed. Every episode passed checks.

Prespecified question: at a FIXED deadline, does material information help choose
centered versus outward low? Required mean repeat-transfer gain >=.03 in BOTH
directions at a faster deadline, plus useful visual/component improvement.

| Duration | Gain repeat 0→1 | Gain repeat 1→0 |
| --- | ---: | ---: |
| 1.2 s | 0 | 0 |
| 2 s | -.03602 | 0 |
| 3 s | +.00484 | -.00426 |

This fixed-deadline test failed. Faster motion did not produce reliable spatial
path-choice benefit.

However, a separate exploratory result appeared: allowing duration to vary gave
material-specific gains +.05927 and +.07571 over a shared 3-second outward path.
Firm/stretch-soft preferred 2 seconds; bend_soft/both_soft preferred 3 seconds.
This was a different question, not a retroactive pass of the fixed-deadline test.

Mean Q for the SAME outward-low path:

| Material | 1.2 s | 2 s | 3 s |
| --- | ---: | ---: | ---: |
| firm | -.27655 | -.07158 | -.23166 |
| stretch_soft | -.22157 | -.06852 | -.21816 |
| bend_soft | -.47028 | -.27300 | -.07468 |
| both_soft | -.45430 | -.30817 | -.09703 |

The effect had support from pair/stationary/corner/footprint metrics, not Q alone.
But a universal intermediate duration had not yet been tested.

### K. Latest: joint path × intermediate duration refinement

48 NEW episodes, job 9028524, all valid: both paths × 2.2/2.5/2.8 seconds × four
materials × two repeats. Reused 32 earlier 2/3-second episodes for combined analysis.
New run used L40S versus earlier RTX 3090. Matched settings, material/repeat seeds,
plans apart from timing, SoftGym revision and container hash were verified; cross-
hardware/run variation is still a limitation. No same-job endpoint controls.

**Outward low at 2.5 seconds became the best shared candidate in both repeats.**

| Candidate set | Material-specific gain 0→1 | Gain 1→0 |
| --- | ---: | ---: |
| New intermediate durations only | +.034061 | +.029418 |
| Combined 2–3-second grid | +.029299 | +.043800 |

The revised criterion was >=.03 in BOTH directions for combined joint selection,
with render/component support. It narrowly failed; we did not round up or move the
threshold. The .03 engineering threshold is not a significance test or scientific
cliff: this is a borderline positive effect, not proof of no useful signal.

Combined selections: firm/stretch-soft choose 2 seconds in both repeats; both_soft
chooses 3 seconds; bend_soft chooses 2.5 versus 2.8. Firm's spatial choice flips
between centered/outward at 2s; the centered choice transfers poorly and reduces
one direction's gain. In the NEW job alone, firm/stretch-soft consistently choose
outward 2.2s. Both-soft's preferred 2.8s spatial path flips; bend-soft is nearly tied.

Inspected all 48 new final top/side renders. Firm/stretch-soft outward 2.2s look
better aligned than 2.5s, with all four component metrics improving. Both-soft
improves toward 2.8s but retains wrinkles. Bend-soft is already well served by 2.5s;
2.8s improves pair error but worsens placement/corner/footprint metrics.

Conclusion: a better universal compromise reduced, but did not erase, the timing
signal. No extra jobs, enlarged grids, or neural training followed this result.

## 6. What is established versus not established

Established within these calibration experiments:

- We can execute reproducible, versioned probes and manipulation scripts, render
  cloth-only model observations and diagnostic comparisons, and extract DINOv2 features.
- Different stiffness settings produce visible deformation differences.
- Some actions have material-dependent rankings; timing currently has clearer
  evidence than small spatial-path refinements.
- Good shared controllers often capture most of the benefit of a coarse grid's
  hindsight per-material choices.
- Poor task performance alone does not establish a material-learning opportunity.

NOT established:

- An RGB probe encoder predicts useful action choices on unseen materials.
- A GRU outperforms an informative image, pooled frames, simple probe statistics,
  or a cheap bending-sensitive rule.
- The explored coefficient range adequately models real fabrics.
- There is a large, robust advantage on the latest task after stronger shared baselines.
- Held-out-material generalization, statistical significance, binary success, or
  reduced practice-fold budgets.
- Novelty relative to the literature. No new literature review was performed for
  the recent pivot suggestions.

Important methodological limits: repeated task selection on the same four calibration
materials; two repeats rather than many independent materials; occasional action-
ranking instability; metric disagreements; deterministic setup does not guarantee
bitwise repeats; cross-run/GPU differences; oracle gains are not learned gains.
Count both probe acquisition and downstream execution when claiming efficiency.

## 7. User priorities and constraints for proposed directions

- A meaningful cloth-handling use case, ideally relevant to robotic handling/folding.
- Material learning should remain central; avoid shifting the problem primarily
  to environmental variation, arbitrary scene recognition, or hidden-state access.
- Image-only inputs to the learned material representation; fixed commands for
  reproducible probes, not command concatenation or material-specific probe scripts.
- Strong, fair static and non-temporal baselines; do not weaken them to manufacture gains.
- Prefer reusing working SoftGym, observations and infrastructure over a restart.
- A semester project for four people, finite compute/time, desire to stop repeated
  trajectory tuning that does not address the underlying research question.
- No specific remaining deadline or total future GPU budget is established here;
  ask before assuming a large new dataset or extensive simulator modifications.
- All trial launches use bounded campaign runners, source snapshots, provenance,
  locks and explicit approval. A runnable simulator does not imply unlimited resources.

## 8. Possible next directions discussed, NOT implemented or validated

1. **Finish a modest version of the existing task.** Test whether visual probes
   recover the small timing advantage, retaining negative results and strong shared
   baselines. Lowest implementation disruption, uncertain practical effect size.
2. **Cross-interaction response prediction.** Observe a fixed pull and predict response
   to a different fixed lift/drop interaction on held-out materials. Start with compact
   silhouette/deformation/settling targets rather than full video generation. This
   tests transferable dynamic information without requiring a fold to need adaptation.
   Using simulator geometry as supervision would explicitly change the original
   unsupervised VICReg objective; it is only a proposal, not an existing result.
3. **Observation sufficiency.** Study single image versus pooled versus ordered video,
   clip duration, probe type and observation budget. Could be part of another task;
   needs an independently meaningful target, not embedding plots alone.

The last recommendation was to stop enlarging this trajectory grid and reconsider
the central question. Do not interpret that recommendation as proving the current
project impossible, or the alternatives original or successful.

## 9. Questions for an outside reviewer / another model

Please give an independent assessment rather than simply endorsing our last idea.

- Is the original hypothesis weak, or have our task/action family and baselines
  simply failed to expose the right material-sensitive decision?
- Does the latest modest timing signal justify a narrowly scoped learning study,
  or is it better treated as a calibration/negative result?
- What cloth-related objectives have practical meaning AND a plausible need to
  infer dynamics from interaction, without merely weakening a universal baseline?
- Can we exploit existing probe/fold data for a falsifiable learning question
  before collecting more? Separate what can be answered now from new-data needs.
- For each proposed direction, specify inputs, outputs, training supervision,
  data split, strongest cheap baseline, practical metric, and cheapest go/no-go test.
- Identify simulator/interface blockers early, especially multilayer grasping,
  missing material realism, or requirements for feedback/new physics.
- What relevant prior work should we inspect to assess novelty? Cite verified
  sources if researching; do not assume a GRU or DINOv2 combination is novel.
- Rank a few feasible directions, including the option of an honest negative
  result, rather than proposing another unconstrained task/parameter sweep.

## 10. Optional source and artifact map

Repository: https://github.com/aaronzhang12/dl_final_project
SoftGym: https://github.com/Xingyu-Lin/softgym
Project specification: `PROJECT_SPEC.md` (contains planned scope, not completed results).

Detailed reports under `cloth_transfer/results/`:
`probe-visual-8219466.md`, `calibration-v2-runtime-repair.md`,
`fold-pilot-v1-status.md`, `fold-trajectory-v2.md`, `task-screen-v1.md`,
`layfold-v1.md`, `learning-v1.md`, `layfold-v3.md`, `layfold-speed-v1.md`,
`layfold-timing-v1.md`. V2 setup/refinement is documented in
`cloth_transfer/docs/LAYFOLD_REFINEMENT.md` and its local campaign outputs.

Interactive local galleries: `cloth_transfer/runs/campaigns/<campaign>/index.html`.
Latest self-contained final-frame comparison:
`cloth_transfer/runs/campaigns/layfold-timing-v1/highlights.html`.
Generated frames, ledgers and large galleries are ignored by Git: a reader with
only this handoff or a Git clone does not automatically have those images.

Useful original references named in the project spec (not a current novelty review):
SoftGym, DINOv2, VICReg, EDO-Net, AdaFold, and “Estimating the Material Properties
of Fabric from Video.” The factual claims above are from our run reports and
observations, not claims that these papers validate our approach.
