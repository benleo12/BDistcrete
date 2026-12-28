# indepcat: conventional DCTR at the independent points, and reweighting one generator's own sample

Two tests that use the trained networks of the paper and train nothing. On the cluster they live in
`/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepcat`; the scripts keep the cluster paths.

## DCTR column of Table 2

The independent points, runs and conventions are those of [`../indepall`](../indepall): runs k = 1..4 of every point,
calibration constant 1, widths divided by B, mean and standard deviation over three networks.

1. `scripts/setup.sh`, `scripts/build.sbatch` (`build_f320.py`): the merged runs and the test sets that link to them (25 GB,
   deleted after the scoring).
2. `scripts/score_cat.sbatch` with `LINES_FILE=tasks/indep.txt` scores the networks, and with `tasks/ctrl.txt` the controls.
   `score_2080.sbatch` does the same on an 11 GB GPU, with the reference in host memory, and `score_cpu.sbatch` on a CPU node.
3. `scripts/collect_cat.py` checks the controls, which repeat the published held-out scores, and prints the column.

## A sample of one generator (Sec. 2.3)

`scripts/own_sample.py` (`own.sbatch`) starts from 4x10^5 events that one generator made at one parameter point and reweights
them to 14 independent points of the same generator, and to the other two generators. `scripts/own_table.py` prints
`own_table.txt`. Between points of one generator the closure widths are 1.11 (Sherpa), 1.24 (Herwig) and 1.14 (Pythia),
against 1.13, 1.19 and 1.15 from the combined reference. To another generator only 1 to 5 percent of the events remain
effective, so use the combined reference for a mixture.
