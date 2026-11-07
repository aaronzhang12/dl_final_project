# Team onboarding: local code, GitHub, Oscar execution

For SSH keys, GitHub authentication, immutable job snapshots, bounded automation,
and teammate-specific setup, follow [AUTOMATION.md](AUTOMATION.md). Its campaign
workflow supersedes manual submission instructions when using the automated runner.

For the next stage's draft splits, feature caching, GRU objective, and folding
pilot, see [LEARNING_FIRST_PASS.md](LEARNING_FIRST_PASS.md). Draft plans and local
fixture tests are not completed dataset collection or trained-model results.

This is the team's default workflow. Edit and commit on your own computer, push to
GitHub, then pull into your own Oscar checkout to run. There is no autosync. An SSH
terminal inside local VS Code does not change which files its editor opens.

## Accounts and sessions

- Every teammate who uses Oscar needs their own approved Oscar account and signs in
  with their own Brown credentials. Do not share accounts, keys, passwords or Duo codes.
- Each teammate needs their own GitHub account and collaborator access to this repo.
  Aaron sends repository invitations; teammates must accept them.
- Each teammate has a separate local checkout and a separate Oscar home checkout.
  Use your own username in SSH commands, not Aaron's `azhan343`.
- Your SSH/OOD shell is a login session. A Slurm allocation is a separate compute job.
  Two login shells do not automatically allocate two GPUs.
- Request compute only when actually using it. We recommend one teammate validates
  the first SoftGym environment, then shares the tested recipe and logs.
- If you launch an OOD interactive app, manage its allocation through OOD/Slurm;
  closing a browser tab is not our procedure for stopping a job. Verify job state.
- A GitHub collaborator invitation does not give access to another person's Oscar
  storage or GPU allocation. Each teammate obtains their own allocation for their jobs.

CCV account and login reference: [getting started](https://docs.ccv.brown.edu/oscar/getting-started).

## Step 1 — Aaron only: publish the initial baseline

**Where: local Mac terminal, not the terminal showing `login010`.**

```bash
cd /Users/aaronzhang/Desktop/dl_final_project
git status --short --branch
git remote -v
PYTHONPATH=cloth_transfer/src python3 -m unittest discover -s cloth_transfer/tests -v
git add .github .gitignore README.md CONTRIBUTING.md PROJECT_SPEC.md cloth_transfer
git diff --cached --stat
git diff --cached --check
```

Review the staged list. It should contain source, configs, docs and tests, not
`external/`, raw data, run outputs, checkpoints or virtual environments. Then:

```bash
git commit -m "Add shared baseline and Oscar onboarding"
git push -u origin main
git status --short --branch
git rev-parse HEAD
```

The commit records changes on your Mac; the push publishes them to GitHub. Save the
printed SHA to compare with Oscar later. If Git requests author identity, configure
your own name/email for this repo and repeat the commit. If GitHub authentication
fails, complete your normal GitHub authentication; do not put tokens into URLs or
send credentials in chat. If a push is rejected, inspect the error; do not force-push.

The repo already has `origin` configured. Do not initialize it again. These commands
are instructions for the owner; no initial commit/push has been performed by the agent.

## Step 2 — Other teammates: clone on your own computer

**Where: each teammate's local terminal, after Step 1 succeeds.**

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/aaronzhang12/dl_final_project.git
cd dl_final_project
PYTHONPATH=cloth_transfer/src python3 -m unittest discover -s cloth_transfer/tests -v
```

The lightweight checks need Python 3.9+; they do not need SoftGym or a GPU. You can
also install the editable package in a local virtual environment using the root
README. Aaron already has a local checkout and skips this step.

## Step 3 — Everyone: make a personal Oscar checkout

**Where: Oscar login terminal.** Aaron is already logged in as `azhan343` on
`login010`; he does not need to open another connection. Others connect from their
own computers with `ssh YOUR_USERNAME@ssh.ccv.brown.edu`.

```bash
hostname
whoami
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/aaronzhang12/dl_final_project.git
cd dl_final_project
git status --short --branch
git rev-parse HEAD
```

For Aaron, `whoami` should print `azhan343`. Compare this SHA with the Mac's SHA; they
should match after the first push/clone. Stop if cloning fails or the directory
already exists; inspect it rather than deleting or overwriting it. For a private
repo, each person must authenticate using their own authorized GitHub account.

`~/projects/dl_final_project` is the permanent source checkout for that user. `~`
means that user's home directory on Oscar, not their Mac home. Do not assume all
teammates see the same files just because they use the same relative path.

## Step 4 — Everyone: create personal output directories

**Where: Oscar login terminal.**

```bash
mkdir -p ~/scratch/cloth-transfer/runs
mkdir -p ~/scratch/cloth-transfer/data
mkdir -p ~/scratch/cloth-transfer/containers
mkdir -p ~/scratch/cloth-transfer/apptainer-cache
mkdir -p ~/scratch/cloth-transfer/apptainer-tmp
```

Keep code in home, bulk outputs in scratch. Aaron's quota report confirms home and
scratch access but **no associated `/oscar/data` directory**. A course group membership
does not establish shared storage. Teammates should run `checkquota` for their own
accounts. Ask course staff/CCV for the approved shared storage location before sharing
large datasets; do not use another person's home directory as an assumed team drive.

Scratch files not accessed for 30 days may be purged. Copy important results to
approved retained storage or download them; preserve small summaries in Git.
[Source: Oscar filesystem](https://docs.ccv.brown.edu/oscar/managing-files/filesystem).

Our demo defaults to the ignored project `runs/` folder. Once the simulator is
working, pass `--output` with a fresh directory under `~/scratch/cloth-transfer/runs/`
to put bulk data in scratch. Merely creating scratch directories does not redirect
program output. Container commands must also bind the required scratch paths.

## Step 5 — First simulator owner: inspect GPU access

**Where: Oscar login terminal.** If your course supplied specific allocation
instructions, use those instead. Otherwise the documented GPU route is:

```bash
interact -q gpu -g 1 -n 4 -m 16g -t 01:00:00
```

This requests one GPU, four CPU cores, 16 GB host RAM and one hour. Wait for allocation.
This is not a request for a particular GPU model. Save any access/account error.
[Source: GPU jobs](https://docs.ccv.brown.edu/oscar/gpu-computing/submit-gpu).

**Where: same terminal after allocation, now on the GPU compute node.**

```bash
hostname
echo "$SLURM_JOB_ID"
nvidia-smi
apptainer --version
command -v conda
command -v python3
module avail anaconda
```

Send the output to the teammate setting up the simulator (or the coding assistant).
An absent `conda` executable can just mean no module is loaded. Do not install Linux,
Docker, drivers or a random current CUDA/PyTorch stack to fix that.

**This is the first setup checkpoint.** Source code is pinned, but the historical
SoftGym container/Python stack has not been verified against Oscar's assigned GPU.
Next we choose the environment, import/test the container with Apptainer, compile
PyFlex and run the rendering demo. The detailed explanation and candidate image
commands are in [OSCAR_FIRST_RUN.md](OSCAR_FIRST_RUN.md). Do not run the generic
Docker helper `scripts/container_shell.sh` on Oscar.

When finished inspecting, `exit` the interactive allocation. In the login shell,
`squeue -u "$USER"` shows remaining jobs. Use `scancel JOB_ID` only for the job you
intend to stop; do not cancel all jobs indiscriminately. No GPU needs to remain
allocated while you wait for setup advice.

## Step 6 — Remaining setup after that checkpoint

The simulator owner completes and records these checks before teammates copy the recipe:

1. Resolve a compatible Apptainer image and Python 3.6 environment on Oscar.
2. Fetch the pinned SoftGym source and compile PyFlex inside the container.
3. Confirm GPU access and headless rendering, then run settle/lift/fold demos.
4. Inspect reset errors, known corner grasps and saved frame replays; retain failures.
5. Record image digest, resolved dependencies, GPU/driver, commands and artifact path.
6. Add a tested Slurm batch script for later runs. No tested Oscar batch script exists yet.

The replay is downloaded as a whole folder: `index.html` plus `frames/`. Open it
locally. The local trajectory preview does not demonstrate physical cloth behavior.

## Daily Git workflow

**Local computer, starting a new task (replace `YOUR_NAME` and task name):**

```bash
git switch main
git pull --ff-only
git switch -c YOUR_NAME/task-name
```

Edit, test, then stage your intended files and commit/push your branch. Open a PR and
get a teammate review. Do not create the same branch again every session.

**Oscar, running an already-pushed task branch:**

```bash
cd ~/projects/dl_final_project
git status --short
git fetch origin
git switch YOUR_NAME/task-name
git pull --ff-only
git rev-parse HEAD
```

Use a clean Oscar working tree. If it has edits, preserve and reconcile them before
pulling; do not discard them. Treat the remote checkout as execution-only for now.
Do not switch branches or pull while a job uses that checkout: wait for completion
or give concurrent jobs separate worktrees/checkouts. Record the execution SHA.

Newly saved local edits are not on Oscar until committed, pushed and pulled. Neither
push nor pull transfers ignored datasets/checkpoints/environments. After a merge,
switch both checkouts to `main` and pull when no running job depends on those files.

Experiments get separate tracked config/notes directories and separate ignored run
directories. A shared baseline does not mean four people editing one config in place.
