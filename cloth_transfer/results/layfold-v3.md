# Layfold-v3: fixed-suspension comparison

Job9020089, frozen commit a5f5778. One approved20-minute GPU allocation,
32GiB/four CPUs,32 episodes. All32 completed and passed artifact/provenance,
precomputed-command, grasp/release and whole-cloth starting-clearance checks.
Slurm COMPLETED, exit0:0, elapsed12m42s.
No training, retry, or extra allocation occurred.

## What changed

Identical .42 pickup (lift2s, hold1s) for every material and path. Only transition
x in {0,-.04} and transition y in {.12,.18} changed. Laydown/fold duration1.5s
each, fold arc.08, release/settle, camera and physics were fixed. Minimum particle
height across all32 task starts was .0481385, above .015. This confirms clearance
at the end of the hold, not continuously throughout pickup. Diagnostic checks
do not gate or replan execution.

## Results

Higher Q is better; means over two repeats. No success threshold is declared.

| Material | Center low | Center mid | Outward low | Outward mid | Repeat winners |
| --- | ---: | ---: | ---: | ---: | --- |
| bend_soft | -0.16846 | -0.11090 | -0.07489 | -0.12412 | retreat_low_fixed / retreat_low_fixed |
| both_soft | -0.09926 | -0.08864 | -0.09006 | -0.09594 | center_low_fixed / retreat_low_fixed |
| firm | -0.20603 | -0.32751 | -0.23662 | -0.32469 | center_low_fixed / center_low_fixed |
| stretch_soft | -0.22088 | -0.30627 | -0.21441 | -0.31969 | center_low_fixed / retreat_low_fixed |

Best shared path: **retreat_low_fixed**, mean Q=-.153995. Per-material in-sample
best means average -.145993: oracle advantage only **.008002**. This optimistic
selection uses the same outcomes for choosing and scoring; it is not model benefit.

Firm gains .03059 from centered low over the shared path, with paired gains
.03094/.03025 versus maximum repeat difference .00374 across these two paths.
This clears the conservative numerical repeat check, but the final render change
is subtle. Bend_soft consistently prefers outward low; switching it to centered
low worsens mean Q by .09358, with obvious curling in both centered-low renders.
Both_soft's mean winner (center mid) beats shared by only .00141 and is not the
winner of either individual repeat. Stretch_soft switches winner across repeats.

As a supplementary sensitivity check, choose all paths using one repeat and
score them on the other: material-specific selection gains -.01114 for0→1 and
+.00773 for1→0 relative to a shared path chosen from the same selection repeat.
There are only two repeats; these are neither confidence intervals nor test
estimates. Do not claim robust aggregate selection benefit from them.

## Render and metric review

Inspected top/side final frames at7.52s for centered-low and outward-low on all
four materials and both repeats. Bend_soft's centered-low path rolls/curls the
cloth; outward-low is visibly flatter and better aligned. Firm's improvement is
small: pair and stationary errors improve, but images remain similar. Stretch_soft
centered-low repeat1 rolls a layer and has much worse pair alignment than repeat0,
despite better footprint IoU and corner error. Both_soft centered-low is also
visibly variable. These disagreements caution against declaring success from
one metric. No screenshots or command schematics entered a learned model.

## Takeaway

This isolates a real material-dependent preference under a common suspended
start, without reintroducing different pickup heights. However, the shared low
outward path is a strong compromise; the extra mean benefit is small and only
firm's deviation has clear numerical repeat support. This is narrower evidence
than a broadly useful material-adaptation benchmark. Do not automatically expand
the grid or scale GRU training. Review the visual significance with Aaron first.

Full interactive gallery: `runs/campaigns/layfold-v3/index.html`.
Self-contained final comparisons: `runs/campaigns/layfold-v3/highlights.html`.
Numeric analysis: `runs/campaigns/layfold-v3/analysis.json`.
Raw episodes: `runs/campaigns/layfold-v3/roots/cloth-t-layfold-v3-0/screen/`.
