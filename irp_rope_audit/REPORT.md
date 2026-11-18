# IRP rope audit — blocked on public dataset access

No density-benefit estimate is available. No recorded trajectories were obtained,
so this is neither a positive nor a negative scientific result. Do not initiate
RGB collection, neural training, or a new simulation campaign on this evidence.
The requested paired-outcome table and performance/path plots cannot be produced
until the archive is accessible.

## Acquisition

Checked local files under the project, Desktop, Downloads, Documents, and a wider
home-directory filename search. No matching archive or extracted Zarr copy was
found. The [official repository](https://github.com/real-stanford/irp) lists a
7.63 GB rope archive. Both published downloads failed during this audit:

- [Columbia archive](https://irp.cs.columbia.edu/data/irp_rope.zarr.tar): HTTP 404.
- [Google Drive archive](https://drive.google.com/file/d/1uv7APODe6yl3vTaBLfOOz5Q9APdZdkqd/view): HTTP 404 through the view/download endpoints; gdown also failed to obtain a public file.

`results/download_checks.jsonl` records endpoint responses. No replacement was
found in the repository's issue listing or the additional mirror search. A
working archive URL or local path is required to continue. These failures do not
establish that the dataset has been permanently removed.

## What the source establishes, and what remains unverified

Inspected authors' repository commit
`bf3c3bcb88ae3a3948037ff27f81e166d96d924d`. This is source inspection, not
verification of the release's actual contents.

The [paper](https://www.roboticsproceedings.org/rss18/p016.pdf) describes three
perturbed starts per action. The executable dataset contract is:

- `dim_keys` and `dim_samples/<key>` provide ordered parameter axes and values.
  Actual length/density values and their units still require archive inspection.
- `traj_occu_rechunk_action` is indexed by two rope axes, three action axes,
  start, then two occupancy-image axes. The stored start count is `shape[-3]`.
- `fill_invalid/nn_valid_action[rope_id, requested_action]` returns the command
  actually evaluated; `fill_invalid/nn_dist` records its displacement. Primary
  candidates must map to themselves across every density. Actual coverage is unknown.
- The [dataset evaluator](https://github.com/real-stanford/irp/blob/bf3c3bcb88ae3a3948037ff27f81e166d96d924d/environments/dataset_environment.py)
  sets `init_id = n_inits // 2`, then, for random starts, calls
  `choice(init_id)`. If there are three starts, this always selects zero.
  We must explicitly index 0, 1, and 2 and verify their existence.
- Occupied pixel indices use meshgrid `indexing='ij'`. Targets map through
  `(coordinate-low)*grid_shape/(high-low)`. Distance is Euclidean in grid
  coordinates, divided by mean pixels per meter. The published simulator config
  implies 2.34375 cm/pixel; actual archive attributes are not yet verified.
- Optional raw paths are filtered for finite coordinates and projected using
  columns `[0,2]` in code. The paper calls its plane Y-Z; preserve the executable
  convention and verify raw axis semantics rather than silently relabeling.
  Availability of raw paths in the download is unknown.
- The authors' goal sampler uses each rope's own `control/max_hitrate > .95`
  mask. Those goal lists are unsuitable for comparing density conditioning.

## Frozen comparison

`frozen_protocol.json` and its SHA-256 record the decisions before any trajectory
scores were observed: nearest 1.0 m and 0.8 m lengths separately; all densities;
25 explicitly listed common geometric targets; nested 9/17-point action axes;
identity remapping and complete-start validity; start-2 primary holdout and 0/1
rotations; equal weighting; lexicographic ties; all requested summaries and
example-selection rules.

The geometric targets span the published raster workspace, not rope-dependent
reachable masks. Some may be unreachable. All remain in the analysis; the report
must identify whether gains are broad or dominated by distant targets. The
archive's actual axes, three-start availability, scale, raw data, and candidate
coverage remain unresolved. This protocol does not claim that these checks passed.

## Reproduction status

CPU dependencies used: Python 3.9.13, NumPy 1.26.4, Zarr 2.18.2, numcodecs 0.12.1.
The metadata inspector reads the Zarr group without loading trajectories or
choosing winners. After obtaining and extracting the archive, run from project root:

```sh
.venv/bin/python irp_rope_audit/inspect_archive.py irp_rope_audit/data/irp_rope.zarr
```

This reproduces the metadata preflight only, **not a completed outcome analysis**.
The scoring/selection/plotting pipeline has not been implemented against an
unavailable, unverified archive schema. Inspector validation used a small synthetic
Zarr fixture, explicitly not IRP data; missing input exits with a clear error.
No Oscar allocation, simulation, training, or encoder extraction was performed.

## Follow-up public-access search (2026-11-18)

Exact archive-name and paper-title searches found no usable alternate download.
Checked the official repository and the three forks returned by GitHub's fork
listing (TTimelord/irp, kurazhv1/irp_project, albiLo17/irp): their README links
repeat the original URLs, and their complete current file trees contain no Zarr
archive. The official repository has no releases. Wayback's exact archive URL
index returned an empty list; the broader data-directory query timed out.
Alternate Drive public download and preview endpoints also returned 404.
Direct Zarr metadata access on the Columbia host returned 404. Candidate migrated
author URLs and Hugging Face searches did not yield a usable copy. Machine-readable
checks are in `results/mirror_search*.json`. This search is not proof that no copy
exists; the next practical route is a restored author link or a copy from a prior
user of the dataset.
