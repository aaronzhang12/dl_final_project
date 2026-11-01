# Experiment records

Create a record with `cloth-transfer new-experiment --owner <name> --name <study>`.
Each generated folder contains `config.yaml`, `provenance.json`, and `README.md`.
Commit these small files. Put outputs under `runs/<experiment-id>/` and publish only
reviewed compact results under `results/`. Avoid committing raw notebooks with large
embedded output; reusable logic belongs in the shared package.

The creation-time Git SHA is a starting reference. Before running, record the actual
execution SHA, dirty diff if any, dataset/cache versions, environment, seeds, and
exact commands. A copied config is a snapshot, not an automatically inherited base.
