# First Oscar session: from your Mac to a cloth replay

This is the starting guide for our team. The older Docker instructions describe a
generic Linux workstation, not the Oscar workflow. Documentation checked October 31,
2026; we have not connected to your account or verified SoftGym on Oscar yet.

For the current copy/paste sequence, use [TEAM_ONBOARDING.md](TEAM_ONBOARDING.md).
It makes Git push/clone the primary workflow; the staging transfer in section 4 below
is only an alternative. Aaron has now confirmed SSH/OOD access as `azhan343`, a login
session on `login010`, personal home/scratch quotas and no associated data directory.
This guide explains the concepts; the team guide tracks the agreed next steps.

## 1. Understand where everything lives

| Place | What we use it for | What you install |
| --- | --- | --- |
| Your Mac | Editing, Git, SSH, lightweight tests, viewing replays | An editor; SSH already comes with macOS |
| GitHub | Sharing code, configs, small reviewed results | Nothing; it does not execute our simulator |
| Oscar login node | File management, submitting jobs, checking access | Project files; no system installation |
| Oscar GPU compute node | Running SoftGym and later training | Our user environment and project dependencies |
| Container on that GPU node | SoftGym's older libraries/Python | A container image and a compatible user environment |

Oscar is Brown's remote cluster, not a cloud VM you need to purchase. Its machines
already run Linux. An SSH session gives your terminal access to a remote machine;
it does not change the operating system on your Mac. Login nodes are shared entry
points; a compute allocation is required before running simulations.
[Source: getting started](https://docs.ccv.brown.edu/oscar/getting-started).

Think of the workflow as:

```text
Mac editor -> code copy on Oscar -> Slurm GPU allocation
                                    -> Apptainer container -> SoftGym
Mac browser <- downloaded replay <-- saved frames and run manifest
```

We keep two Python environments: legacy simulation and modern learning. They share
files, not installed packages. Do not copy a Mac virtual environment to Oscar.

## 2. Connect for the first time

**Run on your Mac, in Terminal.** Replace `YOUR_USERNAME` with your Brown/Oscar username:

```bash
ssh YOUR_USERNAME@ssh.ccv.brown.edu
```

Follow Brown's password and two-factor prompts. Enter secrets only in the login
prompt, not in chat or a repository. A first connection can prompt for host-key
verification; check against trusted CCV information if unsure. The terminal does
not display password characters while you type.

**After login, run in the same terminal (now on Oscar):**

```bash
hostname
whoami
pwd
uname -sm
```

You should see your Oscar user and a Linux host. `pwd` prints the current directory.
Commands in this terminal now affect Oscar, not your Desktop folder. Open a second
Mac terminal if you want to keep a local shell alongside the remote one. `exit`
leaves the current shell; from a login shell it returns you to your Mac.
[Source: SSH](https://docs.ccv.brown.edu/oscar/connecting-to-oscar/ssh).

**Browser alternative:** sign in at <https://ood.ccv.brown.edu/>. Open OnDemand
provides a shell, file browser and interactive applications. It is another way to
reach Oscar, not a different storage service or a separate copy of the project.
[Source: Open OnDemand](https://docs.ccv.brown.edu/oscar/connecting-to-oscar/open-ondemand).

## 3. Inspect access before installing anything

**Run on Oscar's login node:**

```bash
checkquota
ls -ld ~/scratch ~/data
module avail
interact -h
nodes gpu
```

These inspect storage, software choices and GPU availability. A missing `~/data`
can be normal for a class account. Send the relevant output and any course-specific
allocation instructions so we can choose paths and resources without guessing.
Do not paste your entire environment or credential files.

Our suggested organization, subject to your actual access:

- `~/projects/`: your own source checkout and small configs.
- `~/scratch/cloth-transfer/`: temporary runs, frame data and container cache.
- A confirmed shared course/group directory: retained team datasets and checkpoints.

Scratch is temporary: files not accessed for 30 days may be purged. Preserve important
artifacts in approved longer-term storage. Sharing a GitHub repo does not grant
teammates access to your Oscar directories; each person uses their own account.
[Source: filesystem](https://docs.ccv.brown.edu/oscar/managing-files/filesystem).

## 4. Put the project on Oscar

Your current project exists locally and has not been committed or pushed. Setting
`origin` did not upload it. Cloning GitHub will only retrieve commits actually pushed.

The eventual shared workflow is: commit/review/push locally, then each teammate
clones or pulls on Oscar. Do not put datasets or simulation environments into Git.

For an initial private setup check before the first push, use a separate staging
directory. **Run on Oscar's login node:**

```bash
mkdir -p ~/projects/dl_final_project-preview
```

**Run in a second terminal on your Mac:**

```bash
cd /Users/aaronzhang/Desktop/dl_final_project
rsync -av --dry-run \
  --exclude='.git/' --exclude='.venv/' --exclude='__pycache__/' \
  --exclude='cloth_transfer/external/' \
  --exclude='cloth_transfer/runs/' --exclude='cloth_transfer/data/' \
  ./ YOUR_USERNAME@ssh.ccv.brown.edu:projects/dl_final_project-preview/
```

This first command only previews a transfer. Review the listed files, then repeat
it without `--dry-run` to copy them. The source's trailing `./` means the contents of
this directory. Use this for the new staging directory, not to overwrite a teammate's
working tree. It intentionally excludes Mac environments, Git history and large files.

**Back on Oscar's login node:**

```bash
cd ~/projects/dl_final_project-preview/cloth_transfer
ls
```

Expect `configs`, `containers`, `scripts`, `src` and `tests`. After the repo is pushed,
use a separate normal Git checkout as the team's permanent workflow.

## 5. Ask Slurm for one GPU

Slurm is the scheduler: it allocates a GPU machine for a limited time. SSH login
alone does not allocate one. **Run on the Oscar login node**, unless your course has
provided a different partition/account command:

```bash
interact -q gpu -g 1 -n 4 -m 16g -t 01:00:00
```

This requests the GPU partition, one GPU, four CPU cores, 16 GB host RAM and one hour.
Host RAM is separate from GPU memory. Wait for the allocation; a pending queue entry
is not an error. If permission/account errors occur, save the message rather than
trying random partitions. This requests any eligible GPU, not a guaranteed RTX 3090.
[Source: GPU jobs](https://docs.ccv.brown.edu/oscar/gpu-computing/submit-gpu),
[resource flag example](https://docs.ccv.brown.edu/oscar/large-language-models/ollama).

**After the allocation starts, run in that same terminal (Oscar GPU node):**

```bash
hostname
echo "$SLURM_JOB_ID"
nvidia-smi
apptainer --version
command -v conda
command -v python3
```

Save this output. We need the actual GPU/driver and available tools before selecting
the SoftGym environment. `conda` may be absent until an appropriate module is loaded.
Do not interpret that alone as a broken account. When finished with an interactive
allocation, `exit` releases that session and returns to the previous shell. Long
experiments will later use batch jobs so they do not depend on an open terminal.

## 6. Linux, Docker, Apptainer and SoftGym: what to install where

You do **not** install Linux, NVIDIA drivers, or Docker on Oscar. CCV manages the
operating system. Its documented container tool is **Apptainer**, already on compute
nodes; no Apptainer module load is required according to the current docs.
[Source: Apptainer](https://docs.ccv.brown.edu/oscar/singularity-containers/untitled).

A container bundles a program's libraries. Apptainer can import a Docker-format image;
that does not require a Docker daemon. SoftGym's upstream image is a candidate base,
not a verified ready-to-run Oscar installation. It still needs the compatible Python
environment and compiled PyFlex extension.

The following is the **candidate next stage after access and storage are confirmed**,
not a promise that the upstream image works on the allocated GPU.

**On the allocated GPU node:**

```bash
mkdir -p ~/scratch/cloth-transfer/containers
mkdir -p ~/scratch/cloth-transfer/apptainer-cache
mkdir -p ~/scratch/cloth-transfer/apptainer-tmp
export APPTAINER_CACHEDIR="$HOME/scratch/cloth-transfer/apptainer-cache"
export APPTAINER_TMPDIR="$HOME/scratch/cloth-transfer/apptainer-tmp"
apptainer pull "$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif" \
  docker://xingyu/softgym:latest
apptainer exec --nv "$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif" nvidia-smi
```

The `.sif` is an image file stored on Oscar. `--nv` exposes the allocated NVIDIA GPU
to the container. This GPU visibility check is not a rendering or simulation test.
Record any error; the historical image, driver libraries and modern host may need
compatibility work. Do not run the repository's `container_shell.sh` on Oscar: that
helper uses Docker and is for a separate Linux workstation.
[Source: Oscar container execution example](https://docs.ccv.brown.edu/oscar/singularity-containers/accessing-oscar-filesystem/example-container-tensorflow).

**Next checkpoint:** identify an available conda installation or a self-contained
container approach, bind the project/environment paths, create Python 3.6 dependencies,
compile PyFlex inside the container and test rendering. Exact commands depend on the
inspection output above; do not run the generic host environment recipe blindly.
The existing `softgym.sh build` and `demo` commands become useful after those checks.
We will record the working image digest and environment versions once verified.

## 7. See the cloth

Our first target is a headless lift-release demo: GPU physics renders frames to disk
without a desktop window. The runner creates a directory containing `index.html`,
`frames/`, `manifest.json` and diagnostic arrays. After it works on Oscar, download
the whole run directory using Open OnDemand's file browser, or copy it from a Mac
terminal using the actual absolute run path:

```bash
scp -r YOUR_USERNAME@ssh.ccv.brown.edu:/ABSOLUTE/RUN/PATH ./oscar-demo-replay
```

Open the downloaded `oscar-demo-replay/index.html` on your Mac. Keep its `frames`
folder beside it. This replay shows actual simulator images. The existing local
`trajectory-preview.html` only draws the intended picker paths and is not physics.
We can add an interactive desktop viewer after headless rendering works.

## 8. Where VS Code and Jupyter fit

- **VS Code:** an editor connected to remote files. Use CCV's dedicated Remote IDE
  instructions, including its Brown-network/VPN and SSH-key requirements. The current
  Remote IDE page specifies a `vscode` host through a jump host; an older hostname
  remains on the SSH overview. Follow the dedicated guide or ask CCV if they conflict.
  Editing on that node does not allocate a GPU; run compute through Slurm.
  [Source: Remote IDE](https://docs.ccv.brown.edu/oscar/connecting-to-oscar/remote-ide).
- **Jupyter:** useful later for plots and model analysis. Launch an allocated Open
  OnDemand Jupyter app using the chosen learning environment. A notebook's environment
  does not automatically have SoftGym's legacy libraries. Start the first simulator
  check from a terminal to keep the build/runtime boundaries visible.
  [Source: Jupyter environments](https://docs.ccv.brown.edu/oscar/connecting-to-oscar/open-ondemand/using-python-or-conda-environments-in-the-jupyter-app).

## Information needed to tailor the next session

1. Oscar username or existing SSH alias/command (no password/key contents).
2. Whether SSH and/or Open OnDemand login already works; Brown network/VPN status.
3. Course-provided Slurm account/partition/reservation, if any; do not guess one.
4. Shared storage instructions/path, if provided, and the relevant quota output.
5. GPU allocation output: `hostname`, `nvidia-smi`, `apptainer --version`, and available conda/Python.

You can provide the first four items before requesting a GPU. We have not yet made
remote changes, started a cluster job, or verified a working SoftGym environment.
