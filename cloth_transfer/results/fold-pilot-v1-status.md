# Folding pilot v1 status

Job 8568263 failed before any simulation, with elapsed time 0 seconds and exit
1:0. The submitted batch script accidentally joined `mkdir` and `nvidia-smi` on
one line; output redirection therefore targeted a directory not yet created.
This was a launcher bug, not a SoftGym or material-parameter result.

The commands have been separated. An executable test now runs the batch script
against harmless command stubs and checks that provenance artifacts are created.
Shell syntax checks alone did not catch this valid-but-incorrect command.

No folding visuals or quality scores exist from that failed job. It remains in
the ledger. Aaron subsequently approved the remaining allocation for the repaired
16-fold grid; a second successful repeat requires additional approval.

## Completed repaired grid

The [16 archived execution records](fold-pilot-v1-executions.json) contain the measured scores.

Job **8568376**, commit `08f4217`, completed all 16 cells and passed collection
checks. The local synchronized gallery is
`cloth_transfer/runs/campaigns/fold-pilot-v1/index.html`. It includes score tables,
actual-time playback, final settled frames, and individual episode replays.
Pickers are visible in these debugging renders; these are not encoder inputs.

| Material | Low slow | Medium slow | High slow | Medium fast |
| --- | ---: | ---: | ---: | ---: |
| firm | -0.04414 | **-0.04079** | -0.09164 | -0.04129 |
| bend_soft | -0.07880 | **-0.05458** | -0.11754 | -0.06460 |
| stretch_soft | -0.04968 | **-0.04125** | -0.08987 | -0.04209 |
| both_soft | -0.09693 | **-0.07323** | -0.08992 | -0.08200 |

Higher quality is better. `medium_slow` wins for all four materials; the in-sample
per-material best-choice gain over the best global trajectory is zero. Material
variation changes scores, but this grid does not demonstrate a need for
material-conditioned trajectory selection. Lower-ranked trajectories differ
somewhat in order for both_soft, without changing the winner. Near ties such as
firm medium_slow versus medium_fast cannot be interpreted robustly without repeats.

Representative final renders inspected: firm medium_slow/high_slow, bend_soft
medium_slow, and both_soft medium_slow. They show folded-over cloth rather than
obvious collapsed heaps, with differences in alignment and exposed lower layer.
This is not a calibrated binary-success determination; footprint and success
thresholds remain to be established. There is only one successful repeat, so no
repeat uncertainty or held-out generalization claim is justified.

Both approved allocations are consumed (one launcher failure, one valid grid).
No additional jobs are submitted. GitHub SSH fetch on Oscar was verified and
the remote switched to SSH, eliminating reliance on the hourly HTTPS token cache.
