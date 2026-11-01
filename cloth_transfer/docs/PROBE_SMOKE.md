# Current step: non-folding probe smoke test

**Status:** both closer-camera, RGB-only probes passed on Oscar. See the
[visual diagnostic report](../results/probe-visual-8219466.md) for the latest replays.
The [original smoke-test report](../results/probe-smoke-8219255.md) retains setup history.

The immediate goal is one real lift-release clip and one lateral pull-release clip
in SoftGym, with repeatable resets and viewable rendered frames. No folding controller,
representation training, quality predictor, or material sweep runs in this step.

## Current visual diagnostic (v2)

The material encoder receives **ordered RGB only**. Commands, grip flags, probe
IDs, timestamps, material coefficients, and diagnostic geometry remain in the
reproducibility manifest, not model features. `model_frames.json` is a separate
allowlist containing only the 32 ordered RGB paths. A future model loader must use
that allowlist rather than consuming the full run manifest.

`configs/probe_visual.json` moves the fixed camera closer while retaining 480 × 480
rendering and all cloth/solver settings. The existing upstream `render_cloth()`
hides pickers and the ground plane without deleting collision shapes or stepping
physics. Separate debug images retain the pickers and ground. Particle positions,
velocities, and shape states are checked for exact equality before/after rendering.

The v2 grasp start coordinates come from the fixed canonical grid (picker height
0.025), not material-dependent settled particle positions. Each probe type has
one fixed motion for every material. Command hashes are logged; future material
collection must reject inconsistent command hashes within a probe protocol.
Changing protocol settings requires a new version, never per-material tuning.

For this visual check only, capture 98 evenly distributed frames over 3.22 seconds
(approximately 30 fps, with 0.03/0.04-second gaps on the 100 Hz physics grid), plus
the original 32-frame schedule. Overlapping frames are rendered once per view.
This does not increase the model's 32-frame budget or change physics stepping.

- `index.html`: 32 cloth-only frames, roughly 10 fps.
- `diagnostic.html`: 98 cloth-only frames, roughly 30 fps.
- `debug.html`: 98 frames including pickers and ground.

## Probe motions (unchanged from v1)

- Fixed rectangular 48 × 32 particle cloth and the existing demo material parameters.
- Lift-release: acquire the two corners of one edge, lift both 0.15 over one second,
  then release both pickers.
- Lateral pull-release: acquire opposite edge midpoints; hold the left picker fixed
  while moving the right picker outward 0.04 over one second, then release both.
- After release, retract pickers 0.10 upward over 0.20 seconds, then observe two
  seconds of recovery. These are provisional probe settings, not calibrated protocols.
- Fixed 0.01 second physics timestep; 32 uniformly spaced step-index samples include
  the initial and final states. Physics continues between image captures.

The runner verifies intended particle acquisition, release, finite geometry, and
saved-state reset repeatability. Geometry is privileged diagnostic output only. It
does not infer material parameters, score folding, or label a probe physically useful
just because the code completed; we must inspect the replays.

## Oscar setup

Use your own account and a Slurm allocation. The `oscar_runtime.sh environment` step
uses the shared Anaconda Python to invoke `-m conda`, avoiding the broken executable
permission on the shared Conda launcher without modifying that installation.
It resolves for container glibc 2.27 and installs in `~/envs/cloth-transfer-sim`.
Build/setup jobs can use CPU nodes. `exec` requires an allocated GPU.

Each teammate uses their own Oscar account, SSH login, clone, environment, and
Slurm allocation. Never share passwords or assume another teammate's GPU session
belongs to you. Run these commands in an Oscar SSH terminal, not a local Mac
terminal. VS Code Remote SSH can edit that same remote checkout; a local checkout
does not automatically sync. Git transfers reviewed code, not containers or runs.

The instructions assume the repository is at `~/projects/dl_final_project`.
First, in an Oscar login shell:

```bash
cd ~/projects/dl_final_project/cloth_transfer
mkdir -p ~/scratch/cloth-transfer/{containers,apptainer-cache,apptainer-tmp,setup-logs}
export APPTAINER_CACHEDIR="$HOME/scratch/cloth-transfer/apptainer-cache"
export APPTAINER_TMPDIR="$HOME/scratch/cloth-transfer/apptainer-tmp"
export SOFTGYM_IMAGE="$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif"
interact -n 4 -m 16g -t 01:00:00
```

Wait until an allocated compute-node prompt appears. Then run these in that
allocation (skip the pull when the image already exists):

```bash
cd ~/projects/dl_final_project/cloth_transfer
export APPTAINER_CACHEDIR="$HOME/scratch/cloth-transfer/apptainer-cache"
export APPTAINER_TMPDIR="$HOME/scratch/cloth-transfer/apptainer-tmp"
export SOFTGYM_IMAGE="$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif"
test -f "$SOFTGYM_IMAGE" || apptainer pull "$SOFTGYM_IMAGE" docker://xingyu/softgym:latest
bash scripts/oscar_runtime.sh environment
bash scripts/oscar_runtime.sh build
exit
```

Stop if any command fails; do not continue to GPU execution. `exit` returns from
the interactive allocation to the login node. No Docker installation, sudo,
system Conda permission changes, or local Linux installation is required.
The image tag is mutable; compare its SHA256 with the run report before claiming
an identical environment. Direct dependency pins are not a full resolved lockfile.

After the build passes, submit from the Oscar login shell:

```bash
cd ~/projects/dl_final_project/cloth_transfer
sbatch --output="$HOME/scratch/cloth-transfer/setup-logs/probes-%j.log" scripts/oscar_probes.sbatch
squeue -u "$USER"
```

It requests one GPU for at most ten minutes and runs exactly the two probes in
separate processes. Output directories include the Slurm job ID and cannot overwrite
a prior probe. If a probe fails, the job stops and retains the available evidence.
Do not edit/sync the runtime or runner while a job is using it.

The wrapper loads the environment's C++ libraries first, then container graphics
dispatch libraries, then host NVIDIA libraries. A vendor JSON explicitly selects
NVIDIA EGL. This avoids the host EGL wrapper requiring newer glibc than the image.
Rendering is headless: a browser replay is produced without an OOD desktop session.

## Outputs and verification

Each probe saves `manifest.json`, three HTML replays, RGB PNG frames, and
`privileged_geometry.npz`. The manifest includes commands/grip states, timestamps,
source/binary hashes, reset errors, diagnostics and timings. Failed native initialization
may leave status `running`; never interpret that as a successful probe.

Download the entire run directory to inspect the HTML replay locally. Also inspect
initial/manipulation/recovery frames directly. The first validation uses one fixed
material only; material-response comparisons and wider pilot collection come later.

In a **local Mac terminal**, replace `JOB_ID` with the submitted job number and
`YOUR_OSCAR_USERNAME` with your personal account:

```bash
cd /path/to/dl_final_project
scp -r YOUR_OSCAR_USERNAME@ssh.ccv.brown.edu:~/scratch/cloth-transfer/runs/probes-JOB_ID cloth_transfer/runs/
open cloth_transfer/runs/probes-JOB_ID/lift/index.html
open cloth_transfer/runs/probes-JOB_ID/pull/index.html
```

Runs are ignored by Git. Keep code/configurations in Git and copy selected artifacts
explicitly; scratch is working storage, not a durable archive.

The source pin is fixed, but environment and GPU compatibility are not considered
verified until the actual build and rendered probe runs pass. See the run report
for measured outcomes rather than treating this recipe as proof of compatibility.
