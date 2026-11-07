# Folding pilot v1 status

Job 8568263 failed before any simulation, with elapsed time 0 seconds and exit
1:0. The submitted batch script accidentally joined `mkdir` and `nvidia-smi` on
one line; output redirection therefore targeted a directory not yet created.
This was a launcher bug, not a SoftGym or material-parameter result.

The commands have been separated. An executable test now runs the batch script
against harmless command stubs and checks that provenance artifacts are created.
Shell syntax checks alone did not catch this valid-but-incorrect command.

No folding visuals or quality scores exist from this job. The comparison page is
only an empty status page, not a result. One of the two approved allocations was
consumed. Retain job 8568263 in the ledger. A request to use the remaining
allocation for the repaired 16-fold grid is pending human approval; a second
successful repeat would require an additional approved allocation. No automatic
retry or budget reset is permitted.
