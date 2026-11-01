# Working together

Start with [team onboarding](cloth_transfer/docs/TEAM_ONBOARDING.md): each teammate
uses their own GitHub/Oscar accounts, local checkout, Oscar checkout and compute
allocations. Default to local editing followed by commit/push/pull; there is no autosync.
Do not pull or switch branches in a checkout being used by a running job.

- Use short branches named `<owner>/<task>` and submit pull requests to `main`.
- Ask one teammate to review each PR, especially changes to shared interfaces.
- Keep reusable logic in `cloth_transfer/src/cloth_transfer/`. Experiments import
  that code; do not fork copies of the simulator or training pipeline per person.
- Create one folder per experiment using `cloth-transfer new-experiment`.
  Record its owner, hypothesis, config, exact commands, and outcome in that folder.
- Store bulky outputs under ignored `cloth_transfer/runs/<experiment-id>/` and
  datasets under ignored `cloth_transfer/data/`. Share storage locations and hashes,
  never credentials. Commit only compact reviewed summaries/figures to `results/`.
- Agree on schema/interface changes before parallel work. Physics or label changes
  require a new dataset version; retain the old version's provenance.
- Keep source, validation, and test physical configurations disjoint. Adaptation
  must receive support labels only. Mark all synthetic checks as synthetic.
- Run `python -m unittest discover -s cloth_transfer/tests -v` with the package
  installed before opening a PR. Add focused tests when implementing components.

Experiment folders are organized by experiment, with an explicit owner, so each
person can run several studies without changing a shared config in place. Treat
`configs/` as reviewed baselines and copy a baseline into each experiment folder.
Record the Git commit and any uncommitted changes when launching real runs.

Do not commit datasets, checkpoints, secrets, local environments, or generated videos.
Keep final report assets small and link larger artifacts via the team storage ledger.
