# Longer holding does not increase the dose at 80°

**Result:** the 2-second and 8-second holds delivered exactly the same particle
counts for all three settings. This resolves the earlier ambiguity: within this
scene, waiting longer at 80° is not enough to reach the 50% target.

[Side-view clips with synchronized particle cutaways and dose traces](index.html)
· [Actual stream, flowing versus stopped](stream-start-and-stop.png)
· [Dose over time](dose-time.png) · [Measurements](metrics.csv)

| Simulator setting | Dose after 2 s hold | Dose after 8 s hold | Extra dose | Receiver plateau reached after arriving at 80° |
|---|---:|---:|---:|---:|
| 2 | 47.05% (542 particles) | 47.05% (542 particles) | 0 | 1.07 s |
| 6 | 47.40% (546 particles) | 47.40% (546 particles) | 0 | 1.39 s |
| 10 | 46.27% (533 particles) | 46.27% (533 particles) | 0 | 0.82 s |

Every percentage uses the initial 1,152-particle fill. Final outside liquid was
zero for all six pours; final source fractions were 52.95/52.60/53.73%. The last
two seconds of each long hold added zero receiver particles. The entire cycle
increased from 8 to 14 seconds without increasing dose. The replayed 2-second
controls also exactly matched the earlier job's final counts.

The actual side render now clearly shows the falling stream around 1.7 seconds
and its absence at the end of the long hold. A few particles remain around the
lip while tilted: 0.26–0.52% were outside both interiors near the end of the long
hold, but none remained outside at the final upright endpoint. This is distinct
from permanent spill. The companion cutaway projects the actual saved particles
and cup geometry; its front/back walls are omitted **only in the diagnostic
illustration**, not in the simulator. Blue marks source particles, green receiver
particles, and orange particles outside both interiors, including liquid in transit.

**Interpretation:** a common angle adjustment is the next useful feasibility
lever, rather than a longer hold. This experiment does not establish the exact
angle needed. The source walls remain .045 thick, about 18% of the .2452 opening
width. Their thickness was not changed, so this is not a causal test of whether
thinner walls would improve pouring. No material-specific recipe advantage,
learning result, or video-over-still advantage has been established.

Six fixed pours ran in job **9147267**, with viscosity settings 2/6/10 and 2/8-second
holds, identical 1.5-second tilt/return ramps, and 3-second settling. The historical
job-9146370 start files were reused and checked by SHA-256. Physics, fill, geometry,
primary camera and scoring remained fixed. An additional close side camera was
recorded at approximately 30 fps; the portable annotated animations use 15 fps.
These are deterministic replay checks, not independently randomized trials.

All six episodes passed provenance and count reconciliation checks. An independent
audit using recorded shape quaternions reproduced every membership count. Every
extra render was checked not to change exposed positions, velocities or shapes.
The final .5 seconds of receiver counts were constant in all cases. The new side
camera intentionally crops the source body to expose the outlet and receiving rim;
the unchanged primary recordings retain the complete scene.

Allocation: one GPU, four CPUs, 32 GiB, 20-minute cap; actual elapsed **1m35s**.
No retry was needed. The same ledger retains the earlier failures and closure,
records Aaron's continuation authorization, and now closes this diagnostic.
Five allocations and 42 conservatively reserved episodes are recorded in total;
no training, scored grid, further angle sweep or simulator modification occurred.
