# SoftGym environment

**Using Oscar for the first time? Start with
[the Mac-to-Oscar walkthrough](../docs/OSCAR_FIRST_RUN.md).** Oscar uses Apptainer;
the Docker/host-install instructions below are for a generic Linux workstation,
not instructions to install system software on Oscar.

The source is pinned in `softgym.lock.json`. PyFlex compiled and two non-folding
probes rendered on Oscar; see [the measured report](../results/probe-smoke-8219255.md).
Use [the probe-only Oscar recipe](../docs/PROBE_SMOKE.md) for this validated path.
The generic Docker recipe below and other GPU models are not covered by that test;
the environment YAML is not a full resolved dependency lock.

## Hardware boundary

- Simulation: Linux x86_64, NVIDIA GPU/driver, OpenGL/EGL, and a legacy Python 3.6 environment.
- Learning: separate modern Python/PyTorch environment.
- macOS/Apple Silicon: run the local trajectory preview and inspect downloaded replays.
  Docker Desktop does not supply the NVIDIA FleX backend on a Mac.
- Oscar: use Slurm GPU allocations and Apptainer as described in the walkthrough.
  Other hardware/driver combinations still need their own smoke tests.

## 1. Fetch the inspected source (any host)

From `cloth_transfer/`:

```bash
bash scripts/softgym.sh fetch
```

This clones into ignored `external/softgym/` and checks out
`bb383f64cd488062587714abbae38f27ed9f2457`. Repeated calls verify the pin and reject
tracked source edits. It never resets an existing checkout. Source modifications
require a reviewed new pin and rebuilding the extension.

## 2. Create the legacy environment (Linux x86_64)

Install Linux Miniconda/Anaconda and Git on the GPU host first. Run:

```bash
nvidia-smi
bash scripts/softgym.sh env
```

`environment.sim.yml` explicitly selects Python 3.6 to match upstream's extension
build. It pins direct dependencies for this demo; it is not yet a resolved lockfile.
If the solver cannot resolve these historical packages, preserve the solver log and
resolve the legacy environment before changing APIs or upgrading NumPy/Gym.

## 3. Enter the upstream build container

The host needs Docker with NVIDIA Container Toolkit configured. Set the absolute
Linux conda installation path, then run:

```bash
export CONDA_ROOT=/absolute/path/to/miniconda3
bash scripts/container_shell.sh
```

The helper follows upstream's mounted-conda approach. It mounts the project and conda
at the same absolute paths, runs as your UID/GID, exposes GPU 0 by default, and records
image metadata in `runs/setup/container-image.json`. Set `SOFTGYM_GPUS=device=1`
to select another single GPU. It pulls upstream `xingyu/softgym:latest` as a candidate
then launches the resolved image ID. After a successful smoke test, save its RepoDigest
in the lockfile and set `SOFTGYM_IMAGE=xingyu/softgym@sha256:...` to reuse it.
Container tag availability and GPU compatibility still require verification.

Inside the container:

```bash
export PATH="$CONDA_ROOT/bin:$PATH"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cloth-transfer-sim
bash scripts/softgym.sh build
bash scripts/softgym.sh demo --mode settle
bash scripts/softgym.sh demo --mode lift
bash scripts/softgym.sh demo --mode fold
```

The build uses upstream CMake without deleting the build directory. Each demo starts
a fresh process, avoiding multiple FleX environments in one process. The project
package is loaded from `src/` without installing its Python 3.9+ packaging into
Python 3.6. The runner and its imports are deliberately Python 3.6-compatible.

The container helper is headless and does not forward X11. For an already working
native Linux graphical setup, `bash scripts/softgym.sh demo --window` enables the
FleX window. Omit `--window` on a display-less cluster. Headless mode still renders
PNGs using the GPU and is the recommended first path.

## 4. Inspect the run

Each invocation prints a new `runs/sim-<UTC>/` directory containing:

- `index.html` and `frames/*.png`: browser replay with playback/scrubbing.
- `manifest.json`: source/binary hashes, settings, commands, timestamps, reset errors,
  timings, completion/failure reason, and geometry metrics.
- `initial_state.npz`, `geometry.npz`: privileged debug state and final particle geometry.
- `nvidia-smi.txt`: GPU/driver evidence from that run.

Open `index.html` directly or copy the **whole run directory** to your Mac. No web
server is needed. Failed Python runs retain a manifest and available frames. A native
crash may leave `status: running`, which is never valid evidence. Do not feed these
exploratory artifacts into training: the final episode schema, success criteria,
appearance treatment, and split protocol are still pending.

## Validation before collection

Confirm rendering; inspect both corner grasps and release; check reset errors;
audit the pinned reward and width normalization; calibrate workspace/speed/trajectory
bounds and stiffness ranges on temporary materials; then freeze a dataset version.
The demo includes lift-release and a folding path. Lateral pull-release and its
anchoring mechanism remain to be implemented and validated.

After a real smoke test, save `conda list --explicit`, `python -m pip freeze`, image
RepoDigest, build log, GPU model/driver, exact command, representative frames, and
throughput. These supply the working environment lock, not this candidate recipe.

## Evidence from this development machine

Source inspection and the pinned fetch succeeded. Host: Darwin arm64; `nvidia-smi`
is unavailable. `bash scripts/softgym.sh build` rejects this platform before building.
No CUDA/PyFlex installation, physical demo, or cluster run has been completed here.

Upstream references: [setup](https://github.com/Xingyu-Lin/softgym/blob/bb383f64cd488062587714abbae38f27ed9f2457/README.md),
[container instructions](https://github.com/Xingyu-Lin/softgym/blob/bb383f64cd488062587714abbae38f27ed9f2457/docker/docker.md).
