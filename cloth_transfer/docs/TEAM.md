# Team workstreams

Complete [team onboarding](TEAM_ONBOARDING.md) first. Each teammate uses their own
Oscar account and workspace. Coordinate one initial simulator setup owner before
duplicating environment builds. Shared course storage has not been established;
Aaron currently has only personal home/scratch access.

Choose owners together; these are suggested lanes for four teammates, not assignments.

| Lane | Shared modules | First deliverable |
| --- | --- | --- |
| Simulation and controls | `sim/`, `control/` | Verified resets, two probes, bounded folds, throughput pilot |
| Data and features | `data/` | Versioned episode schema, physical splits, manifests and frozen feature cache |
| Representation and prediction | `models/`, `training/` | Stage A encoder, Stage B scorer, static and pooled controls |
| Adaptation and reporting | `adaptation/`, `evaluation/`, `analysis/` | Ridge head adaptation, support/query isolation, paired material summaries |

Review module boundaries together before implementation. Data/schema changes need
review from all affected lanes; simulator labels must remain separate from learned inputs.

## Milestone gates

1. Simulator feasibility: verified environment, repeatable resets/probes/folds,
   metric tests, and measured pilot throughput. Calibrate on temporary materials.
2. Data: freeze physics/protocols/evaluator, reserve fresh test materials, validate
   manifests and feature-cache provenance, then collect a small source corpus.
3. Learning: non-collapsed material encoder, frozen Stage A, and all three predictors
   trained on matching source folds with explicit freezing checks.
4. Evaluation: shared support prefixes, source-centered output-layer ridge fitting,
   fresh query resets, practice budgets 0/2/5, and material-level paired uncertainty.
5. Delivery: reproducible commands/environments, measured resource ledger, compact
   figures/tables, representative failures, and limitations.

Current status: repository organization, experiment tooling, shared trajectory code,
local preview, and a source-pinned simulator demo with candidate setup instructions.
The GPU smoke test is pending; no milestone is complete.
Implement the simulator-independent tests listed in PROJECT_SPEC.md
alongside each component. Optional studies remain disabled until the core works.
