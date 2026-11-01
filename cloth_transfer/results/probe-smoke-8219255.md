# Non-folding probe smoke test — Oscar job 8219255

## Scope and outcome

On November 1, 2026, both lift-release and lateral pull-release completed in real
SoftGym on Oscar node `gpu2503`, NVIDIA RTX A5500. Slurm reports COMPLETED, 26 seconds
total job time. No folding trajectory, learned controller, model, training,
material sweep, or larger pilot was run. No GPU jobs remained after validation.

Each probe used one fixed 48 × 32 cloth, 322 physics steps (3.22 simulated seconds),
and saved exactly 32 rendered PNGs plus an HTML replay and diagnostic geometry.
Both acquired the intended particles, released both pickers, and retained finite
particle positions. Saved-state reset errors were exactly zero for positions,
velocities, and shape states in each within-process reset check. This does not
establish cross-device or repeated-rollout determinism.

| Check | Lift-release | Lateral pull-release |
| --- | --- | --- |
| Grasped particle IDs | 0, 1488 | 768, 815 |
| Maximum sampled displacement | 0.149321 | 0.039819 |
| Final mean displacement | 0.070941 | 0.016006 |
| Maximum sampled height | 0.154321 | 0.005000 |
| Physics/observation wall seconds | 1.625 | 1.537 |
| Render/save wall seconds | 1.039 | 0.834 |
| Runner total wall seconds | 10.857 | 5.024 |

Distances are simulator coordinates, not experimentally calibrated physical units.
Inspection of initial, near-peak manipulation, and final PNGs confirms that the
lift raises an edge into a curved drape and settles back onto the ground with
translation; the pull remains on the ground and visibly distorts the edge. The
cloth is visible but relatively small in the frame. No appearance-based material
inference or physical realism claim follows from this smoke test. A sensible next
step is reviewing these two clips together before changing camera or probe settings.

## Artifacts

Local directory (ignored by Git): `cloth_transfer/runs/probes-8219255/`.

- Open `lift/index.html` and `pull/index.html` in a browser.
- Each probe includes `manifest.json`, `frames/`, `privileged_geometry.npz`.
- Run root contains `project-source.tar.gz`, checkout SHA, working-tree diff,
  image SHA256, GPU details, and downloaded probe job logs.
- `setup-provenance/` contains Conda explicit package records and pip freeze.

Oscar copy: `~/scratch/cloth-transfer/runs/probes-8219255/` under `azhan343`.
Setup logs and environment records remain under `~/scratch/cloth-transfer/`.
Scratch is not a durable archive. Teammates should use their own accounts and
copies rather than sharing this account or relying on access to its directories.

## Reproducibility and compatibility

- SoftGym commit: `bb383f64cd488062587714abbae38f27ed9f2457`, tracked source clean.
- Project baseline: `b354ddebbc1dbb8a97025a00391bc5adbdd23bdf` plus uncommitted probe
  implementation captured in the source archive. No agent commit or push was made.
- Image: Ubuntu 18.04, glibc 2.27, CUDA toolkit 9.2; Apptainer 1.4.1.
- SIF SHA256: `4685e61cd726013f1da6511f2d203427352cdf93078b5903cc14a6e64e412c00`.
  This is a SIF file hash, not an OCI registry digest; `latest` remains mutable.
- Python 3.6.13, imported NumPy 1.19.5, Gym 0.14.0, Pillow 6.1.0.
- Build succeeded in CPU job 8218959; simulator dependencies live separately
  from the future learning environment at `~/envs/cloth-transfer-sim`.
- Initial pip resolution replaced Conda's NumPy 1.17.2 with 1.19.5. The YAML now
  requests 1.19.5, but a clean creation from that final YAML has not been rerun.
  Conda explicit records alone do not reproduce pip overrides; retain both records.
- Run manifests embed the source lock as it existed before validation, where
  `gpu_smoke_test_passed` was false. Their top-level validity fields describe the
  completed probes. The repository lock was updated only after inspection.

## Failures retained, not counted as successes

- Job 8219148: injected host EGL dispatcher required glibc 2.33. Fixed by selecting
  the image's compatible graphics dispatcher and the host NVIDIA vendor library.
- Job 8219230: system C++ library lacked GLIBCXX_3.4.29. Fixed library search order
  to prefer the environment's C++ runtime before container system libraries.
- Job 8219249: lift physics and rendering passed, but replay export failed in the
  ASCII locale. Its manifest prematurely reports completed; this run is NOT an
  end-to-end success. Export now explicitly uses UTF-8 and precedes success marking.
- Failed run directories remain on Oscar; their job logs were downloaded alongside
  the successful run. No simulator source patch was needed for these fixes.

Local verification: 14 unit tests passed, including an ASCII-locale replay export
regression test; shell syntax and Git whitespace checks passed.
