# Bounded Oscar calibration workflow

## Scope and approval

Run orchestration on your Mac (Python 3.9+); simulation runs only in Oscar Slurm
allocations. This is a resumable command-line workflow, not an unattended daemon.
The coordinator may propose and commit follow-up stiffness plans after inspecting
results. The runner does not invoke an LLM or claim to judge visual usefulness.

The current approval covers one campaign: at most **three single-GPU jobs, ten
minutes each, 48 episodes total including retries**. The first plan is
`configs/material_screen_v2.json`: eight materials/controls, two probes each.
Do not create another campaign to evade these limits. New budgets need human
approval. Only one infrastructure retry is allowed, for confirmed NODE_FAIL,
BOOT_FAIL, or PREEMPTED; it consumes the same budget and repeats the same commit
and plan. Scientific failures, timeouts, or authentication failures require review.

Aaron additionally authorized a runtime repair and rerun after job 8562895 failed.
Use `approve-repair --campaign calibration-v2 --approved-by Aaron --rationale ...`
after committing the reviewed fix, then `submit --retry-of cloth-c-calibration-v2-1`.
This records the old/new code baselines and consumes the single retry allowance;
it does not reset the three-job/48-episode budget. Physics and plans cannot change.
Submissions now explicitly request 32 GiB RAM and four CPUs. SoftGym is mounted
read-only at `/softgym` to avoid legacy fixed-size asset-path buffers overflowing
on long worktree paths. Source revision and binary provenance checks still apply.

Fixed: 1.8-second window, probe commands, camera, sampling, mass, geometry, physics,
and RGB-only model inputs. Adapt only stretch/shear in [0.1, 1] and bend in
[0.01, 1]. Keep the initial baseline and final baseline repeat. Calibration data
is not a train/test split; do not use held-out test performance to select cases.

## Accounts and authentication (each teammate separately)

Each teammate needs their own Brown/Oscar account, GitHub collaborator account,
SSH key, checkout, environment, and Slurm allocations. Never share credentials.
Connect to Brown VPN when off campus. Following
[Brown's SSH-key instructions](https://docs.ccv.brown.edu/oscar/connecting-to-oscar/ssh/ssh-key-login-passwordless-ssh/mac-linux-windows-powershell),
reuse an existing key when available; otherwise generate one locally with a
passphrase. Copy only its `.pub` file to Oscar's `~/.ssh/authorized_keys`, preserving
existing entries. Keep `~/.ssh` mode 700 and `authorized_keys` mode 600.

For example, run on your Mac (substitute your username and existing public key):

```bash
ssh-copy-id -i ~/.ssh/id_ed25519.pub YOUR_USERNAME@ssh.ccv.brown.edu
ssh YOUR_USERNAME@sshcampus.ccv.brown.edu
```

Complete authentication yourself. Verify any new host fingerprint with CCV before
accepting it; never disable host checking. A passphrase-protected private key may
need unlocking in your local SSH agent. Never copy the private key to Oscar.
Add a local `~/.ssh/config` entry, substituting your own account:

```sshconfig
Host oscar
    HostName sshcampus.ccv.brown.edu
    User YOUR_USERNAME
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
    StrictHostKeyChecking yes
    ServerAliveInterval 30
    ServerAliveCountMax 2
```

Aaron's campus connection was verified against the existing trusted
`ssh.ccv.brown.edu` host key using `HostKeyAlias ssh.ccv.brown.edu`. Do not blindly
copy host keys or aliases if your connection does not verify. Test a fresh
noninteractive connection: `ssh -o BatchMode=yes oscar hostname`.

Oscar login and GitHub authentication are **separate**. A Git remote stores an
address, not permanent authentication. HTTPS needs a token/credential helper, not
your GitHub password. A temporary cache expires and may differ across login nodes:

```bash
# On Oscar, interactively; never paste a token into a command or this repository.
cd ~/projects/dl_final_project
git -c credential.helper='cache --timeout=3600' fetch origin
```

For durable GitHub SSH authentication, create a separate key on Oscar, register
its public key with your own GitHub account, and verify GitHub's published host
fingerprint before switching the remote to SSH. Follow
[GitHub's verification instructions](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/testing-your-ssh-connection).
Do not use plaintext credential storage or agent forwarding as a shortcut.

Aaron's Oscar project now uses `git@github.com:aaronzhang12/dl_final_project.git`
with the existing Oscar `~/.ssh/id_rsa` key registered as a GitHub authentication
key. An actual SSH fetch was verified without the HTTPS credential cache. The
repo-specific SSH command selects this identity and retains strict host checking.
No private key was copied off Oscar. The key lives in the shared home directory,
so it is available across Oscar nodes, unlike the process-local token cache.

For teammates, register your own Oscar public key once at
[GitHub SSH keys](https://github.com/settings/keys), then verify access before
changing the remote. Use your own existing key filename (never another user's):

```bash
# On Oscar, after registering YOUR public key with YOUR GitHub account:
GIT_SSH_COMMAND='ssh -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes' \
  git ls-remote git@github.com:aaronzhang12/dl_final_project.git HEAD
git remote set-url origin git@github.com:aaronzhang12/dl_final_project.git
git config core.sshCommand 'ssh -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes'
git fetch origin
```

Verify any new GitHub host fingerprint against GitHub's official list first.
SSH avoids the one-hour token-cache expiry; it is not irrevocable or eternal
access. Removing the key or repository permission revokes access. A protected
private key may require unlocking through an SSH agent; do not remove its
passphrase or store a plaintext GitHub token merely to automate authentication.

## Git and execution

1. Edit and test locally. Use a dedicated campaign branch; commit and push it.
2. Oscar's development checkout must be clean. Fetch/pull with `--ff-only` only
   when updating it intentionally; never reset, clean, or stash-pop to hide changes.
3. The runner fetches the pushed commit and creates a detached worktree under
   `~/scratch/cloth-transfer/campaigns/<token>/source`. It submits from that exact
   snapshot, not from an editable development checkout. There is no autosync.
4. The existing built SoftGym source is symlinked into the snapshot and explicitly
   bound read-only during execution. Do not rebuild/change the shared simulator
   while jobs use it. Conda/image/source prerequisites must already be installed
   using `OSCAR_FIRST_RUN.md` and `SIMULATOR.md`; the runner does not install them.

From the local repository root, after committing and pushing reviewed changes:

```bash
python3 cloth_transfer/scripts/oscar_campaign.py init --campaign calibration-v2 --host oscar --approved-by Aaron
python3 cloth_transfer/scripts/oscar_campaign.py preflight --campaign calibration-v2
python3 cloth_transfer/scripts/oscar_campaign.py submit --campaign calibration-v2 --rationale "Approved 1.8-second mixed-stiffness second screen"
python3 cloth_transfer/scripts/oscar_campaign.py resume --campaign calibration-v2
open cloth_transfer/runs/campaigns/calibration-v2/index.html
```

`init` is once only and freezes the approved code commit. `resume` polls no more
than once per minute, downloads terminal-job artifacts, and stops for review.
Closing your Mac does not cancel a submitted Slurm job; rerun `resume` later.
`status`, `collect`, and `report` are also available. Keep the ignored local ledger
and Oscar intent markers: they are required for restart safety. Do not run the
same campaign from a second Mac or delete its ledger to start over.

Reservations are persisted before submission. Local/remote locks and a unique
remote intent prevent accidental duplicate submissions. If SSH drops during
submission, use `status`/`resume`, never a new submission. Missing acknowledgement
or accounting stays unresolved rather than assuming no job exists. An unresolved
reservation counts against the cap and requires human reconciliation.

## Review and bounded iteration

The dashboard links synchronized galleries and records states/review notes.
The ledger records commits, plan hashes, tokens, job IDs, reservations, and errors.
Collection checks provenance, settings, resets, grasp/release, command consistency,
frame schedules, RGB allowlists, and clipping. These checks do not replace looking
at actual rendered frames or independently assessing physics.

Inspect lift and pull clips, baseline repeat consistency, curvature, amount lifted,
recovery, and final configuration. Record exact cases/times and quantitative
differences; do not infer usefulness from different parameter labels alone.

```bash
python3 cloth_transfer/scripts/oscar_campaign.py review --campaign calibration-v2 --decision continue --evidence "REPLACE with actual visual and metric findings"
```

Only after successful collection/review may the coordinator create a new plan in
`cloth_transfer/configs/calibration/`, commit/push it, and submit with `--plan` set
to that repository-relative path and a scientific `--rationale`. Only calibration
JSON and results reports may differ from the frozen code. Stop early if additional
jobs are not informative. A `stop` review prevents further ordinary submissions.

## Agent roles and current limitation

Versioned role templates live in `cloth_transfer/agent_roles/`: planner chooses
bounded comparisons, operator runs the CLI, reviewer inspects actual artifacts.
The coordinator owns approvals, budgets, commits, and handoffs. Roles inherit
permissions; they are not security sandboxes.

This environment denied writes to `.codex`, so the templates are **not installed
or verified as active subagents**. To install them yourself from the repository root:

```bash
mkdir -p .codex/agents
cp cloth_transfer/agent_roles/*.toml .codex/agents/
```

Reload Codex and verify that it discovers the roles using the
[official subagent documentation](https://learn.chatgpt.com/docs/agent-configuration/subagents).
Until then, execute these roles sequentially in the main session. No background
agent service is installed and no future iterations occur without an active
coordinator session.
