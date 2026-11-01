# RGB-only probe visual check — Oscar job 8219466

November 1, 2026. Both probes completed on `gpu1504`, NVIDIA A40, in a 32-second
Slurm job. No folding, learning, or material sweep was run. The original SIF and
clean upstream SoftGym source pin were reused without recompilation or patches.

## What changed

- The material encoder contract is ordered RGB only. Commands, protocol IDs,
  timestamps, and privileged diagnostics are reproducibility records, not inputs.
- Camera moved from `[0, 0.82, 0.82]` to `[0, 0.46, 0.46]`; resolution stays 480².
- Upstream `pyflex.render_cloth()` removes the picker graphics, their shadows,
  and the floor from the RGB view. Collision shapes remain in the simulation.
  The resulting black background is intentional, not a failed render.
- A separate debug replay preserves the visible pickers and floor.
- Fixed grasp targets derive from the canonical mesh with picker height 0.025,
  rather than reading settled particle coordinates. Probe v2 has no material input
  and no response-adaptive commands. Grasp failures are rejected, not corrected
  with material-specific actions.
- Physics, mesh, material coefficients, and motion durations remain unchanged.
  The fixed-target definition is versioned; v1/v2 data must not be silently mixed.

## Checks and artifacts

Each probe passed intended-grasp, release, finite-geometry, and exact saved-state
reset checks. At every capture, particle positions, velocities, and shape states
were identical before and after rendering. This verifies the checked state is
unchanged by the two render calls, not general cross-device determinism.

Per probe: 322 physics steps, 3.22 simulated seconds, 32 model-candidate frames,
98 higher-rate diagnostic frames, and 98 debug frames. The model and diagnostic
schedules share 12 frames, so 118 distinct cloth-only PNGs are stored. The 98-frame
schedule uses 0.03/0.04-second gaps, approximately 30 fps; the 32-frame version is
approximately 10 fps. Physics still advances at 100 steps/second.

Local artifacts: `cloth_transfer/runs/probes-8219466/` (ignored by Git).
Oscar artifacts: `~/scratch/cloth-transfer/runs/probes-8219466/` in `azhan343`'s account.
For each of `lift/` and `pull/`:

- `index.html`: 32-frame cloth-only replay.
- `diagnostic.html`: higher-rate cloth-only replay.
- `debug.html`: higher-rate picker-visible replay.
- `model_frames.json`: only an ordered `rgb_frames` path list; checked for 32 existing files.
- `manifest.json`: reproducibility details, commands/hash, all timestamps, and checks.

The initial cloth occupies about 294 × 124 pixels versus roughly 150 × 70 before.
Direct inspection confirms the curved lifted edge and pulled edge remain visible
without spheres. Foreground bounds across all saved cloth-only frames were
`x=[22,387), y=[71,306)` for lift and `x=[93,407), y=[181,306)` for pull in a 480²
image: neither clip is cropped. Other future materials may need more camera margin;
choose one fixed framing for the full protocol, not separate tracking crops.

| Probe | Rendering/saving wall seconds | Runner total wall seconds |
| --- | --- | --- |
| Lift | 4.481 | 12.077 |
| Pull | 3.871 | 7.059 |

Command SHA256 values (targets/grips/phases, excluding measured low-level actions):

- Lift: `5647841567807f80c55615f3e8e5343813697fa1a6c1d1c8c64774a32956c9cd`
- Pull: `af9a2613c9ae13e48f2af5b3e99a826e54ef55e7d3a6a33b7f7c141c8b67b5b3`

These are reference hashes for this fixed protocol, not a claim that multiple
materials have already been tested. Future collection must compare hashes within
each probe type. No model loader or training has been implemented; the RGB-only
allowlist establishes the boundary for that later work.

Seventeen local tests passed. Higher-rate capture improves inspection but has not
been shown necessary for learning; keep the 32-frame model budget provisional
until the user reviews both replays. No commit or push was made.
