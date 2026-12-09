# The strict test on fresh events only

Tables 1 and 2, the rank scan of Fig. 5 and the learning-band comparison of Fig. 4 compare the
reweighted reference with independent runs at the held-out points. In the published run, each
held-out run of this strict test pooled the original run with four extensions of new seeds, k1 to
k4, into 400,000 events. Half of the original 80,000 events had chosen the network. This folder
scores the same networks again on the four extensions alone: 320,000 events per point, of which
the scorer reports on a random half, 160,000. None of these events entered training or the choice
of the network.

The code ran on the Symmetry cluster at Perimeter in November 2026, in the folder
`/mnt/beegfs/bassi/reweighting/lmx_runs/oos`. `docs/REPRODUCE.md` gives the commands in order. The
scripts keep the cluster paths of that run, as those of `analysis/symmetry` do.

| here | on the cluster | what |
|---|---|---|
| `scripts/` | `oos/scripts` | the data folders, the scoring, the learning-band comparison and the collection |

The rescored results feed the paper through `analysis/stats` (the division by B), and nine of
them were replaced later by `analysis/resel` (the photon-free checkpoint selection).

## scripts

- **Data.** `make_fresh.py abc` and `make_fresh.py v3` build `oos/data/abc_f320_nb` (the 16
  held-out runs of Stages A to C) and `oos/data/v3_f320_nb` (the 48 of Stages D and E and the
  mixture). Each held-out run keeps rows 80000 to 399999 of the pooled photon-free files of the
  published run, `maxent_code/data_abc_h400_nb` and `maxent_code/data_stagePURE17_v3_h400_nb`, that
  is k1 to k4 only. Every other file is linked as in those folders. The script checks the kept rows
  against the extension files (`gen/data_abc_ext_nb`, `gen/data_ext_nb`) row for row and array for
  array, and writes `BUILD_CHECK.json` with the event count and the sha256 of the two new files of
  each held-out run. `build_oos.sbatch` runs it for both sets.
- **Scoring.** `lines_fac.txt` (51 lines, factorized networks) and `lines_cat.txt` (18 lines, DCTR)
  are the lines of `symmetry/rerun/specs/strict_fac.txt` and `strict_cat.txt` without the Orig
  sets, with `DATA` set to the two folders above. `array_oos.sbatch` scores `NPAR` lines side by
  side in each array element, each with `score_oos.sh`, and skips a line whose result is complete.
  `score_oos.sh` has the logic of `symmetry/rerun/score_p2_lmx.sbatch`: same code, networks,
  reference, split rule and estimator. It differs in the data, in the calibration constant, fixed
  at 1 (`LADDER_SCORE_T=1.0`), and in where the result goes, `output/oos/<name>.json` in the run's
  folder. It writes no weights and no fingerprint, and a DCTR network reads a private copy of the
  logit cache. `DRYRUN=1` runs every check without scoring.
- **Learning band.** `cov_oos.sbatch` runs `wifi_coverage.py` again for `MIXGEOV3S9`,
  `MIXGEOV3S9s1`, `MIXGEOV3S9s2` and `MIXGEOV3M8S9` on `v3_f320_nb`, with the production fit, export
  and reference, into `output/oos/wifi_coverage_<tag>.json` (`\Cov*`, `\CovEight*`, Fig. 4). It
  uses all 320,000 events of each held-out run.
- **Collection.** `collect_oos.py` runs on the login node. For each of the 69 results it lists the
  published width, the width on the same pooled events at calibration constant 1, and the
  fresh-only width. It builds three folders of links to the run's `output/`: `farm_pub`, `farm_k1`
  and `farm_fresh`, the last with the 69 fresh results and the four coverage files in place of the
  published ones. On each it runs `phase2tools/make_numbers.py` with `NUMBERS_TEST=1` and
  `SUFFIX=_lin`, which writes to `/tmp`, copies the macros to `oos/numbers_test_<tag>.tex`, and
  runs `kscan_collect.py` in the farm, which writes its `rank_scan_final.json`. It writes
  `COLLECT.md` and `collect.json`. `farm_fresh/output` is the input of `analysis/stats`.
- **Selection record.** `selection.py` reads the stored training records and gives, for every
  model the paper quotes, the chosen checkpoint and the choice with the expected no-difference
  width as the target, into `oos/selection.json`. It reads the stop widths of the published
  trainings, which include the photons radiated by the beams. Its docstring says a photon-free
  selection was not possible, since a training keeps only its chosen checkpoint;
  `analysis/resel` made it by training every network again.

All 69 fresh results were present when `collect_oos.py` last ran (`COLLECT.md`). The macros of
`farm_pub` equal the paper's `numbers.tex` before this test, all 615 of them.
