# Fold acceptability: geometry and tolerance sensitivity

November 14, 2026. Offline analysis only; no new simulation, model training or
allocations. Analyzed all 48 outward-low episodes across six durations, including
24 same-job episodes at 2.2/2.5/2.8s. Other durations came from the earlier RTX3090
job; the intermediate job used L40S. All are calibration data, not test results.

## Conclusion

A fixed path does not produce equally acceptable folds at every speed. However,
there is no established application-specific acceptance boundary in this project.
Under loose tolerances, the shared 2.5s duration passes every material and repeat.
Per-material choices reduce motion time by .225s on the same-job grid, with no
observed failures in these two repeats. Under tighter alignment requirements,
material-specific durations can improve coverage, but wrinkle treatment changes
which folds qualify and the intermediate grid does not cover all materials.

Do not launch another grid solely because one post-hoc threshold makes adaptation
look useful. These results establish conditional opportunities, not a validated
pass/fail standard. No acceptance labels are frozen and the previous Q-based
stopping rules remain unchanged.

## Factors measured independently

All distance errors are divided by full canonical cloth width (.29375), NOT the
width of the folded footprint. For example, 8% is .0235 simulator coordinates;
this is not a calibrated real-world centimeter tolerance.

1. Particle-to-particle mean and 95th-percentile 3D correspondence error across
   matching halves. Recomputed means match recorded pair errors within 1e-7.
2. Open-edge alignment: mean, p95 and maximum matching-particle error on the three
   open boundaries. The internal fold boundary is excluded; endpoints of side
   boundaries remain included. This is correspondence error, not nearest-edge
   distance, so sliding along an edge is not hidden.
3. Worst of four corner-to-ideal-target errors, supplementing the existing mean.
4. Stationary-half mean and p95 displacement from its canonical target: an aligned
   but translated fold should not count as correctly placed.
5. Footprint IoU and target coverage. These measure planar coverage, not stacking
   correctness or absence of wrinkles; existing discretized raster metrics retained.
6. Raised-fabric extent: p95 minus p5 of final particle height, plus maximum extent.
   This is ONLY a curl/height proxy. It includes normal layer thickness and fold
   radius, misses flat creases and can miss localized defects below the p95 cutoff.
7. End-of-settling stability recorded separately: maximum Q range over the last
   seven samples (~.3s) across all episodes was .001112; maximum final component-RMS
   velocity .01011 simulator units/s. Scores are fairly stable over that window;
   this does not prove completely settled fabric or longer-term invariance.

Pair/edge distances also include finite layer separation. The tests use an ideal
coincident-layer fold to verify indexing, not to define physically attainable zero
error. Several metrics are correlated; combining them with AND gates expresses
constraints, not independent evidence or a new weighted score.

## Tolerance sensitivity, not learned or validated acceptance

Profiles below are illustrative engineering tolerances, chosen for a transparent
sensitivity analysis after seeing this calibration dataset. They are not human
annotation-derived labels, industrial standards, or thresholds selected on fresh data.
All gates must pass; no weighted average lets good placement conceal a poor edge.

| Profile | Mean pair max | Open-edge p95 max | Mean drift max | Worst corner max | Height extent max | IoU min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict | 5% | 8% | 4% | 8% | 3% | .90 |
| Moderate | 8% | 12% | 7% | 12% | 5% | .85 |
| Lenient | 12% | 18% | 10% | 18% | 8% | .80 |

We also tested all 729 combinations of these six three-valued tolerances, and
removed the height gate as a separate alignment-only sensitivity check. The grid
is arbitrary: counts across it are NOT probabilities that the task is worthwhile.
Strict full criteria reject every episode, partly because ordinary folded thickness
exceeds the height threshold. That is a warning about the criterion, not proof that
all folds are visually unusable.

## Same-job result: the strongest comparison

Under the lenient full criteria, counts of passing repeats:

| Material | 2.2s | 2.5s | 2.8s | Fastest observed passing duration |
| --- | ---: | ---: | ---: | ---: |
| firm | 2/2 | 2/2 | 2/2 | 2.2s |
| stretch_soft | 2/2 | 2/2 | 2/2 | 2.2s |
| bend_soft | 2/2 | 2/2 | 2/2 | 2.2s |
| both_soft | 0/2 | 2/2 | 2/2 | 2.5s |

Choose on one repeat, evaluate on the other, then reverse: both directions choose
shared 2.5s and adaptive [2.2,2.2,2.2,2.5] for these four materials. Both methods
pass 4/4 on each evaluation repeat. Adaptive mean motion time is 2.275s, saving
.225s (9% of motion time, about 3.2% of a cycle including fixed 2s pickup, 1s hold,
1.5s settling). This is a hindsight material-ID lookup tested across repeats, not
a trained RGB selector, and 2/2 is not an established reliability estimate.

Under moderate full criteria, bend_soft passes 2.5/2.8s, stretch_soft passes
2.2/2.5s, firm passes only one repeat at 2.5s, and both_soft has no passing candidate.
Firm 2.2s has excellent alignment but height extent ~5.2%, just above the 5% gate.
That rejection conflicts with a broadly favorable visual assessment. Without the
height gate, firm passes 2.2s, but both_soft still has no passing intermediate
candidate (mean pair error ~8.5–9.5% even at 2.8s exceeds the 8% allowance).

Across all 729 full tolerance combinations, 12 permit a shared selected duration
to pass all four materials in both transfer directions; the same 12 allow the
adaptive selector to do so. Six produce positive equal-coverage time savings in
both directions. This is narrow sensitivity-grid support, not a significance test.

## Supplemental pooled endpoint result

The pooled dataset adds 1.2/2/3s from the earlier GPU job. Under lenient full rules,
shared 2.5s still passes all four; adaptive choices 2/2/2.2/2.5s average 2.175s,
saving .325s. Hardware/run differences remain a confound.

Under moderate ALIGNMENT-ONLY rules (height reviewed visually, not automatically
gated), the fastest acceptable choices on both selection repeats are:

- firm: 2.0s;
- stretch_soft: 2.0s;
- bend_soft: 2.5s;
- both_soft: 3.0s.

These pass all four materials on the opposite repeat. The selected shared candidate
passes only two in each direction; mean adaptive duration is 2.375s. This is a
coverage advantage, NOT a comparable-reliability time-saving claim: there is no
shared candidate demonstrated to satisfy every material under these rules. With
the height gate restored, both_soft no longer qualifies, including at 3s. Do not
silently drop the wrinkle factor and present the more favorable result as final.

## What the render review supports

Reviewed final top/side grids for firm, bend_soft and both_soft across all six times
and both repeats in this review; stretch_soft was inspected in the preceding full
48-frame review, with its numeric geometry reanalyzed here. Firm 2–2.2s appears
cleaner than fast1.2s, with increasing displacement/overhang at slower times.
Bend_soft improves from curled/uneven shorter motions toward 2.5s. Both_soft still
has visible local wrinkling at durations that pass lenient rules; a permissive
rule means those imperfections are being accepted, not that they disappeared.
No manual binary labels were claimed as ground truth.

Selected ranges across both repeats, all distances percent of full width:

| Material / duration | Mean pair | Edge p95 | Mean drift | Worst corner |
| --- | --- | --- | --- | --- |
| firm / 2.2s | 4.3–4.5 | 5.1–5.2 | 3.5–3.7 | 4.0–5.0 |
| firm / 2.5s | 6.2–6.5 | 7.1–7.8 | 6.3–7.1 | 7.0–8.3 |
| bend_soft / 2.2s | 8.3–9.2 | 11.1–12.2 | 4.3–4.5 | 6.1–8.4 |
| bend_soft / 2.5s | 5.5 | 6.4–6.6 | 1.0–1.2 | 5.9–6.0 |
| both_soft / 2.2s | 13.4–14.1 | 16.9–17.5 | 8.8–9.5 | 11.0–11.1 |
| both_soft / 2.8s | 8.5–9.5 | 9.9–11.1 | 1.6–2.4 | 7.2–8.1 |

Thus meaningful geometric differences exist; whether they cross an application
acceptance boundary remains a task-design decision.

## Probe cost and recommendation

Let acquisition/inference overhead per fabric batch be H seconds and verified
per-fold saving be delta. Break-even is more than H/delta folds (assuming no extra
failures). The two 1.8s observation windows alone total 3.6s, giving an optimistic
16-fold break-even at delta=.225s, or at least 17 folds for positive savings.
Actual resets, handling, inference and preparation add overhead. A hanging still
already available during the common setup could be much cheaper. Do not confuse
simulated motion savings with measured GPU runtime or real-robot throughput.

Recommendation: no new allocation based solely on these post-hoc gates. For a
rough-fold application, shared2.5s already looks adequate and the saving is modest.
For precise folding, the conditional alignment advantage merits discussion, but
first specify the acceptable edge/placement deviation and whether residual curls
are allowed. Height extent should remain a diagnostic until its relationship to
unacceptable wrinkles is validated. A blinded usability review would be stronger
than further threshold adjustment; then freeze a rule before fresh materials.

## Reproduce and inspect

```bash
PYTHONPATH=cloth_transfer/src .venv/bin/python -m unittest discover -s cloth_transfer/tests -p test_acceptability.py
.venv/bin/python cloth_transfer/scripts/analyze_fold_acceptability.py
```

Outputs: `cloth_transfer/runs/acceptability-review/analysis.json` (all metrics,
source/geometry hashes, failed gates, repeat-transfer choices and sensitivity),
`tables.md`, and `index.html` (readable review and links to render grids).
The analysis does not modify original metrics, labels, simulator or campaign ledgers.
