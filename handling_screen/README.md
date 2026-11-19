# Which physical interactions are worth learning from?

The [continuous goal-conditioned study](continuous_push/README.md) compares 64 with 512 candidate strokes, follows adaptation through five practices, and measures what a filmed nudge buys relative to a full push. It includes paired 1080p execution videos and the source, validation and confirmation records.

The few-shot confirmation measures how quickly practice closes the first-push gap. On 160 fresh exteriors, one nudge plus two practice pushes matched the five-push image controller within the prespecified 2 mm margin. Against the stronger shared-action controller after five pushes, the first qualifying probe budget was also five. [Practice curves, probe costs and paired comparisons](few_shot/README.md)

The final project evaluates first-push placement on 80 fresh container exteriors. Watching a small fingertip nudge reduced executed placement error by 9.77 mm. A separate tray translation alone increased it by 4.14 mm. [Held-out experiment, paired comparisons and replays](zero_shot/README.md)

The [general pushing study](general_push/README.md) tests whether short observations help select a goal-directed push on unfamiliar objects, with matched friction/loading controls and separate measured robot data.

The [everyday-container pushing pilot](container_push/README.md) tests which persistent properties of loaded and empty household objects help a robot choose a push. It includes matched friction controls, held-out scans and actual probe and push replays.

The newer pilots include the [swivel cart and loose-load tote](docking/README.md) and [flexible stock feeding](sheet_feed/README.md), with animated probes, execution replays and matched-material controls.

The follow-up tests actual robot trajectory choices, mixed continuous object dynamics, nonuniform and combined probes, and visible carton reorientation. [Trajectory-selection experiments and replay animations](motion_v2/README.md)

## Shortlist

1. **Opaque-package inspection** has the strongest evidence for learning a compact, reusable temporal representation. Gentle exterior motion predicts the peak contact force on an internal insert during an unseen handling pulse. An eight-number embedding transfers to a different braking waveform with few labels.
2. **Granular feeder qualification** has the clearest probe-choice experiment. Watch a grain bed during a tap or rocking motion with the gate closed, then predict the fraction that passes through three apertures on independent packings. Frame order contributed much less consistently than the choice of interaction.
3. **Off-center pushing** has the clearest robot action-selection result. Probe video improves which fingertip offset to use. A swap between visually matched objects with different hidden loads removes the advantage. The current point pusher works poorly on weighted spheres.

These are simulation feasibility results. References to an insert, grain bed or parcel describe the simulated system. Real-fabric video results are discussed separately below. All runs used local CPU processes.

## Inspect the simulated package before a stronger handling event

Both probes act on the exterior of a package on a compliant fixture. They are a short force pulse and a windowed frequency sweep. The visible shell moves freely in one horizontal direction. A retained insert can move inside, engage soft stops and rebound. The shell and insert masses, stiffness, damping, free travel, stop properties, shell width and fixture parameters vary. A line-camera renderer projects the opaque shell onto 128 RGB pixels with nuisance position, shade and pixel noise. The temporal input used for the best results is the shell centroid extracted from those pixels. The prediction target is the **peak contact force between insert and stop**, measured during a separate handling motion.

![Simulated responses of a matched pair](matched-shells.png)

The matched example fixes the shell, insert mass and command. The two mounts differ in stiffness, damping and travel. The hidden-force trace is available only during scoring. This force measures contact severity in the model. Product damage and real shipping limits would require physical measurements.

**Four-level prediction.** Train on 2,400 packages, validate on 320 and evaluate on 480 independently generated packages at twice the integration rate. The four query pulses have peak amplitudes of 2.25, 3.3, 4.5 and 5.7 N. Errors below are mean absolute errors across packages and queries.

| Input and predictor | Peak-force error, N |
|---|---:|
| Shared median | 1.88 |
| Static image-derived features, two seeds | 1.90 / 1.90 |
| Pooled features | 1.90 / 1.89 |
| Shuffled trajectories | 1.79 / 1.87 |
| Extrema of position and velocity | 1.22 / 1.21 |
| Frequency-feature nearest neighbor | 1.19 |
| Frequency-feature neural predictor | 1.16 / 1.12 |
| Ordered tap alone | 1.14 / 1.13 |
| Ordered sweep alone | 1.18 / 1.19 |
| Both ordered trajectories | **1.11 / 1.12** |

The spectral neural predictor essentially ties the second ordered seed. Static appearance and pooled position lose substantial information. An assumed 8 N contact limit gives a separate operational diagnostic. Both ordered probes picked the exact highest acceptable level for 54–56% of packages, compared with 31% for the shared choice. They overrated about 21.5%. This error rate matters for any proposed handling application. The earlier single-pulse pilot's 2 N threshold gave 98.3% positives and was uninformative. Its direct pixel GRU also underperformed the frequency-feature baseline. [Four-level results](shock-envelope.json) · [Initial pilot](inspection.json)

**Transfer the representation.** A new encoder learned an eight-number embedding by predicting the four original pulse outcomes on 2,400 source packages. Freeze it, save and reload its weights, then fit a linear head for a new biphasic acceleration-and-braking waveform. The head receives labels for the indicated number of separate adaptation packages. Evaluation uses 480 further packages. No target waveform labels enter encoder training.

| Adaptation packages | Static features | Frequency features | Full ordered tracks | Frozen encoder, two seeds |
|---:|---:|---:|---:|---:|
| 16 | 2.15 N | 2.24 N | 2.36 N | **1.77 / 1.59 N** |
| 64 | 2.04 N | 1.81 N | 1.76 N | **1.47 / 1.41 N** |
| 160 | 2.02 N | 1.50 N | 1.58 N | **1.39 / 1.36 N** |

The comparison here uses linear target heads and one nested adaptation sample per budget. It tests the value of source supervision. A richer nonlinear predictor trained with more target labels is a different comparison. The controls include a frozen random network of the same architecture. [Transfer scores](transfer.json)

**Give the frequency baseline the same source supervision.** Across 20 resamples of the adaptation pool, a frozen encoder trained on frequency features was competitive at 16 labels. It gave 1.63 / 1.80 N versus 1.71 / 1.74 N for the ordered tracks. At 64 labels the tracks gave 1.45 / 1.42 N versus 1.48 / 1.52 N for the pretrained frequency features. The more defensible result is that learning a compact representation on related source interactions helps when target labels are scarce. The temporal advantage over untrained static or shuffled inputs is larger than the advantage over a well-trained frequency representation.

**Change the internal mechanism.** With the source encoder fixed and a linear head trained on 160 single-insert packages, fresh three-compartment packages gave 1.89–1.90 N error against 2.30 N for frequency features. With a new head trained on two-compartment examples, the ranking on three compartments depended on seed. The independent compartments interact through the same visible shell. All still share the same one-axis mechanics and camera. [Structural shift](compartments.json)

## Predict granular flow before opening a feeder

The collection includes round, four-sided, six-sided and triangular grains, with variation in size, aspect, size dispersion, friction and restitution. There are four matched friction settings per visible grain geometry. A 2-D contact simulation settles 30 grains into a hopper. A tap and an oscillatory rock use different initial packings and a closed gate. Each target trial starts from another fresh packing and opens one of three apertures for one second. The target is the measured discharged mass fraction. Counts and underlying grain parameters stay out of the RGB models.

![Closed-gate probe and separately simulated discharge](grain-handling.gif)

Train on 144 materials from 36 geometry groups at 240 Hz. Test on 96 fresh materials from 24 new geometry groups at 360 Hz. Four independently initialized trials per aperture estimate mean discharge. Correlations between the two pairs of repeats are .82, .72 and .58 at 20, 28 and 36 mm. Packing stochasticity sets a real limit on single-trial prediction.

| Method | Absolute error in predicted fraction discharged, percentage points |
|---|---:|
| Shared mean | 26.7 |
| Exact grain geometry, linear baseline | 22.9 |
| Static RGB | 17.0 / 17.4 |
| Simple bed-motion features | 15.3 |
| Tap alone | 16.5 / 16.5 |
| Rock alone | **14.4 / 14.5** |
| Pooled clips | 14.6 / 15.1 |
| Shuffled clips | **13.4 / 14.0** |
| Both ordered clips | **13.1 / 14.7** |

The static model sees the settled bed, which already carries friction and packing information. The result supports studying which observation to acquire. Temporal order has no consistent advantage across seeds. The application is forecasting throughput for a feeder with known hardware. The 2-D approximation, small grain count and absence of cohesion limit any claim about industrial powders. [Full results and single-trial decisions](granular.json) · [Actual probe frames](grain-probes.png)

The granular network uses a blue-minus-red contrast image and fixed spatial averaging before its learned frame encoder. On fresh single trials, a first-seed ordered model selected the narrowest opening meeting an 80% mass-discharge target 53.6% of the time versus 45.1% for static RGB. Testing one actual discharge at each width gave 59.6%, at a cost of three open-gate trials. Swapping the probe to the opposite friction in the same geometry family reduced correct selection to 15.4%.

**Can a static view decide who needs a probe?** An additional grain experiment uses one initial frame from the rocking fixture. A source-trained predictor estimates each aperture's throughput from that frame. Another model learns from 96 calibration batches how much error rocking usually removes, given the static predictions. Among 80 new batches, probing half by this rule gave 15.5 / 14.9 percentage points of error, versus 16.9 / 15.8 for a random half. Group-bootstrap intervals included zero improvement over random in both seeds. Probing every batch gave 13.9 / 12.6. [Probe allocation](grain-routing.json)


## Select a push or a tray motion

These two screens share two 0.6-second probes, an off-center fingertip nudge and a moving-tray pulse. They have separate query interactions. The first bank consists of boxes, cylinders and weighted balls. Each set of four has identical outer geometry, crossed friction and lateral ballast settings. Object dimensions, start pose, offsets and speed perturbations vary. Screens use two independent probe captures and two query perturbations per object. The 48-object preliminary smoke was followed by 96 development objects and 72 evaluation objects. All variants from a held-out silhouette stay out of training. These are idealized uniform-color renderings with controlled backgrounds.

| Selection task | Shared | Exact shape class | Static RGB | Pooled RGB | Ordered RGB | Other-repeat object-specific reference |
|---|---:|---:|---:|---:|---:|---:|
| Point-push placement, mm | 61.4 | 60.5 | 60.5 / 58.4 | 51.4 / 53.2 | **52.0 / 51.4** | 47.5 |
| Tray transport cost, s | 1.567 | 1.367 | 1.404 / 1.401 | 1.332 / 1.324 | **1.290 / 1.313** | 1.221 |

**Pushing.** Select one of seven lateral offsets for a 120 mm pusher stroke. Score final center distance from a destination 105 mm away. Orientation is unconstrained. Ordered RGB helped most for cylinders. For the first seed, error was 18.1 mm for boxes, 30.8 mm for cylinders and 107.0 mm for balls. A ball that stayed at its starting location would score 105 mm. Comparing only pooled and ordered encoders gives no consistent order advantage. Checking matched objects addresses whether motion just helps recognize shape. Swapping in a same-silhouette probe with opposite ballast raised error to 61.6 / 63.5 mm. Swapping both hidden settings raised it to 64.9 / 66.4 mm. These swaps also exchange the probe nuisance realization. [Matched-object swaps](wrong-probe.json) · [Actual pushes](fresh-push.png)

At 480 Hz with another query perturbation, the ordered RGB-moment predictor achieved 51.2 mm, versus 59.0 mm static and 59.6 mm using a shape-specific feedback brake tuned on source objects. An exploratory center-following feedback controller performed poorly at 234 mm. These two controllers do not exhaust feedback strategies. On a separate set of 64 entirely new triangular and chamfered objects, the original ordered RGB models achieved 29.3 / 28.8 mm. The shared push already achieved 30.3 mm. New shapes preserved little advantage over that baseline. [Timestep and feedback](stress.json) · [Tuned feedback brake](feedback.json) · [Unseen shape families](novel.json)

**Tray.** Select a duration from .30 to 1.15 seconds for a 300 mm transfer. Score duration plus an assumed two-second recovery cost if peak planar slip exceeds 20 mm. Every weighted ball violated the limit at every duration. The shape controller and best ordered seed violated it on exactly one third of evaluations. Most of the benefit was shorter transfers for boxes and cylinders. Two probes cost 1.2 seconds before resets, against about .05–.08 seconds saved per transfer over shape. A single transport cannot pay for both probes under this timing. On the two new polygon families the shared .9-second choice beat the learned policies. **Deprioritize this task.** [Results](confirmation.json)

**Passive conveyor guide.** Choose one of eight fixed rails, then measure lateral error when the object crosses the downstream plane. Reaching the 40 or 75 mm target lane showed little reproducible gain across models, seeds and timesteps. The 40 mm lane gave 35.5 mm error with a shape controller and 35.1 / 36.5 mm with ordered RGB. **Stop this candidate.** [Actual guide trajectories](confirmation-conveyor.png)

## What happened on real fabric

I retrieved and CRC-verified all 90 original RGB video members and the laboratory measurement table. These are 30 real fabrics filmed at three wind strengths. The first few opening samples showed little motion. The final protocol uses two separate two-second windows beginning at 40% and 70% of each recording, sampled at 24 fps and downsampled to 128 pixels square. The local cache contains all 8,640 RGB frames and 52 measurement rows for 30 fabrics. The full source MP4s were temporary. [Bouman and colleagues' MIT Fabric Properties Dataset](https://people.csail.mit.edu/klbouman/pw/projects/materialproperties/dataset.html) · [Local contact sheet](data/real-fabric/real-fabric-contact-sheet.jpg)

**Airflow selection fails the measurement check.** This camera looks at the front of the hanging specimen. A physical out-of-plane clearance angle cannot be read directly. I tested projected hem depth, silhouette shape, pixel motion and frequency features. The stronger-wind outcome was lateral silhouette excursion measured in pixels over each two-second window. The two windows of the same strong-wind video ranked fabrics with Spearman correlation **.055**. A shared mean gave **4.96 px** held-out absolute error, scaling weak-wind excursion proportionally gave **7.27 px**, and weak-video shape and motion features together gave **5.42 px**. This sample does not support using those short clips to select fan strength. It also does not resolve whether a longer recording or a side-view angle would predict clearance.

**Predicting a real material property has more substance.** With leave-one-fabric-out ridge regression, static silhouette features predicted log10 bending stiffness with .194 mean absolute error. Combining static appearance, motion and frequency features gave .176, against .255 for the shared mean. Log10 area-weight error fell from .180 for static shape to .167 for the combined features. A small direct-RGB GRU trained in five grouped folds did worse than its static counterpart in both seeds. The 30 fabrics support an inexpensive external check on representations. The evidence for training an independent deep model on these videos is weak. [Feature results](real-fabric.json) · [Grouped neural results](fabric-video.json)

## Reproduction

Use Python with NumPy, Pillow, PyTorch and PyBullet for rigid tasks. The granular simulator also uses Pymunk 6.9.0. Matplotlib is used only for the matched-shell explanatory figure. Commands below run from this directory. Outputs ending in NPY, NPZ and PT are local regeneration artifacts. The scalar result tables and review images are retained alongside the scripts.

```sh
python collect.py
python collect.py --count 72 --group-start 24 --output confirmation.npz
python collect.py --count 64 --group-start 101 --novel-shapes --output novel.npz
python evaluate.py
python conveyor.py
python confirm.py
python stress.py
python feedback.py
python novel.py
python wrong_probe.py
python package_inspection.py
python shock_envelope.py
python transfer.py
python compartments.py
python inspection_figure.py traces
python inspection_figure.py plot
python granular.py
python granular.py --groups 24 --start 36 --rate 360 --output granular-fresh.npz
python granular_learn.py
python grain_review.py
```

The rigid and granular comparisons average over physical objects or materials. Where reported, uncertainty is a paired percentile bootstrap over whole geometry groups. The two neural seeds measure training sensitivity, not independent experimental replication. These are exploratory comparisons across multiple candidate tasks, with no adjustment for multiple comparisons. A final project should reserve new objects after choosing the task.

The earlier rigid calibration and closed campaign ledgers are untouched. The new screens run in their own directory. Development and evaluation banks are deterministic from the commands above. Replaying the published generator reproduced an example nudge pixel-for-pixel and matched the push and tray scores in each of the development, confirmation and new-shape banks.


```sh
python granular.py --groups 20 --start 60 --rate 360 --output granular-routing.npz
python grain_routing.py
```

The reference environment used Python 3.9.13 on Apple silicon. The five core package versions are pinned in the requirements file. The public fabric-data helper takes an explicit FFmpeg executable. The acquisition used FFmpeg 7.1 from imageio-ffmpeg 0.6.0. No cluster setup or GPU is needed to reproduce these screens.


The real-video analysis can run directly on the retained local cache. On a fresh checkout, supply an FFmpeg binary and populate the cache using the original archive. The archive contains about 13 GB compressed. The extractor streams and validates each complete member and keeps only the two windows.

```sh
python real_fabric.py --ffmpeg /path/to/ffmpeg --cache data/real-fabric
python fabric_analysis.py data/real-fabric
python fabric_video.py data/real-fabric
```
