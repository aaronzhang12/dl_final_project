# Bounded completion of placement-grid-v1

Aaron authorized finishing the fourteen missing outcomes and diagnosing failure.
Use `approve-completion` on the existing ledger, then submit `placement_completion`.
One additional single-GPU allocation, ten minutes, 32 GiB/four CPUs, fourteen
original cases (indices 34–47). No automatic retry or further grid expansion.
The original failure/reservation stays recorded: cumulative reservation 66 episodes,
three allocations. No successful case is rerun. Physics, episode implementation,
paths, scoring, and original plan stay unchanged.

Job 9106967 failed on gpu1505 after 00:09:29, exit 1:0, batch MaxRSS 1749232K.
The episode process exited 255 during FleX CUDA driver initialization, before
writing a manifest. Startup nvidia-smi reported an NVIDIA A40 with driver
575.57.08. This is not a Slurm timeout or reported OOM kill. A transient driver
or resource fault is plausible but not established: there is no failure-time
CUDA error code or administrator kernel log in the old artifacts. Do not claim
that adding RAM or changing cloth parameters fixes this.

The recovery captures host nvidia-smi -q and container libcuda path, cuInit return,
and device count before execution and on exit (including failure). Diagnostics
run only in the GPU allocation. No simulation/driver rebuild or automatic retry.

Reuse the exact saved bend-soft repeat-1 suspended state from job 9106967,
checking its committed SHA256 before copying data into the new output directory.
Stretch-soft and both-soft repeat-1 starts were not yet created; use the original
unchanged pickup/hold protocol and share their realized starts across actions.
The latter remain reproducibility replays, not independent robustness trials.

Merge successful outcomes for analysis with explicit source-job provenance;
never overwrite the failed episode or mark the failed original job completed.
Review all new final renders before comparing both selection/evaluation directions.

## Recovery result

Commit 842813c, job 9109375, node gpu2603: COMPLETED, exit 0:0, elapsed
00:05:08, batch MaxRSS 1639740K. All fourteen outcomes passed the campaign audit.
Container cuInit=0, cuDeviceGetCount=0, device_count=1 both before and after the
run; driver resolved through Apptainer's /.singularity.d/libs/libcuda.so.1.
No simulation/physics change was needed. This successful new allocation supports
a runtime/infrastructure failure rather than a deterministic bad cloth case;
it does not identify the original fault. Confirming that would require CCV's
failure-time GPU/kernel logs from gpu1505. No message to CCV was sent.
