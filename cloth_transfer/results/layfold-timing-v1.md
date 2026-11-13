# Joint path/duration refinement

Job 9028524 completed with exit 0:0; all 48 episodes were collected and passed
provenance, plan, execution and start-clearance checks. Execution commit ececd62.
Minimum whole-cloth task-start height .048158 (> .015). One bounded 20-minute GPU
allocation, 32 GiB/four CPUs; no retries or training. GPU: NVIDIA L40S.

Four calibration materials × two paths × 2.2/2.5/2.8 seconds × two repeats.
The combined analysis reuses 32 endpoint episodes (2 and 3 seconds) from job
9024127, which used an RTX 3090. Checked material/repeat-matched settings, SoftGym
revision, container hash and plan compatibility excluding duration/name fields.
Different hardware remains a confound for combined comparisons; no fresh endpoint
controls were run. Hashes and source paths are stored in combined-analysis.json.

## Result

Best shared candidate in both selection repeats: outward low at 2.5 seconds.
Choose a shared candidate and per-material candidates on one repeat and score
on the other; reverse. Higher Q is better.

| Candidate set | Repeat 0 → 1 gain | Repeat 1 → 0 gain |
| --- | ---: | ---: |
| New intermediate durations only | +.034061 | +.029418 |
| Combined 2–3-second grid | +.029299 | +.043800 |

Neither meets >=.03 in BOTH directions. Do not round .029299 up to a pass or
change the threshold. These are borderline positive calibration effects, not
proof of no material dependence, statistical significance, or learned benefit.
The intermediate shared candidate substantially reduces the endpoint-only gains.
No further search or training is automatically authorized.

Across the combined grid, both repeats select 2 seconds for firm/stretch-soft,
3 seconds for both-soft, and 2.5 versus 2.8 seconds for bend-soft. Firm's spatial
path selection changes across repeats: centered 2s chosen using repeat0 performs
worse than the shared candidate on repeat1. This contributes to the borderline
combined result. Within the new job, both firm/stretch-soft choose outward 2.2s.
Both-soft's 2.8s path choice flips; bend-soft's 2.5/2.8s choices are nearly tied.

## Visual and component review

Inspected all 48 new final top/side renders, arranged by material, duration, path
and repeat. Centered paths frequently curl/roll; outward paths are generally
flatter. Firm/stretch-soft outward 2.2s have better alignment than outward 2.5s.
Both-soft is wrinkled at 2.2s and improves at longer durations, though residual
wrinkles remain. Bend-soft outward 2.5s already appears well folded; changing to
2.8s does not produce a clear improvement.

For outward paths, mean metrics (2.5s → preferred new duration):

| Material / comparison | Pair error | Stationary error | Corner error | Footprint IoU |
| --- | --- | --- | --- | --- |
| firm, 2.5→2.2 | .01877→.01293 | .01958→.01065 | .01340→.01055 | .87941→.91592 |
| stretch-soft, 2.5→2.2 | .01602→.01283 | .01771→.01171 | .01347→.01126 | .86743→.89882 |
| both-soft, 2.5→2.8 | .03142→.02644 | .01147→.00591 | .01674→.01410 | .89464→.89575 |
| bend-soft, 2.5→2.8 | .01615→.01276 | .00327→.00640 | .01078→.01181 | .92711→.87957 |

Thus timing benefit for firm/stretch-soft and both-soft has component support;
bend-soft exhibits a metric tradeoff and does not need adaptation away from 2.5s.
Only four previously explored materials and two repeats are available. Preserve
this as a modest, uncertain adaptation opportunity; stop expanding the grid and
discuss the project direction rather than claim a decisive benchmark.

## Review artifacts

- `runs/campaigns/layfold-timing-v1/highlights.html`: self-contained final comparisons.
- `runs/campaigns/layfold-timing-v1/index.html`: all interactive clips.
- `runs/campaigns/layfold-timing-v1/intermediate-analysis.json` and
  `combined-analysis.json`: complete repeat-transfer choices, gains and source hashes.

Reproduce with `scripts/analyze_timing_screen.py`, as documented in
`docs/SUSPENDED_TIMING.md`.
