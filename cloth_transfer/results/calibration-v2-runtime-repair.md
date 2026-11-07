# Calibration v2 runtime repair

Job 8562895 failed on gpu2107 after 43 seconds. All sixteen episodes exited 134
with `buffer overflow detected`, before recording any frames. Slurm reported
FAILED (not OUT_OF_MEMORY), with batch MaxRSS 1501408K against a 16G request.

The snapshot introduced a long logical `PYFLEXROOT`. Pinned PyFlex constructs
asset paths using unchecked strcpy/strcat into 100-byte buffers in
`bindings/pyflex.cpp` and `bindings/opengl/shadersGL.cpp`. The snapshot prefix alone
exceeds that capacity. This explains a concrete overflow path; the GPU rerun is
the integration check, not the local tests.

Repair: bind the unchanged, pinned SoftGym source read-only at `/softgym`, use
that path for both import verification and PYFLEXROOT, and reject overly long
paths before loading PyFlex. No simulator rebuild, physics, probe command,
camera, material, or frame-sampling changes. Increase RAM to 32G as requested;
explicitly request four CPUs in the submission command.

Aaron authorized fixing and rerunning this failure. The campaign records a
one-time repair approval with old/new Git SHAs. The original failed allocation
and 16-episode reservation remain; the rerun consumes the single retry and a
second 16-episode reservation within the existing 3-job/48-episode ceiling.

Local validation: 39 unit tests pass, including a long-path regression and
repair-approval/budget tests; shell syntax and Git whitespace checks pass.
