# The closure width divided by B

The scorer divides the sum of the squared pulls of an observable by B - 1, where B is the number of
retained bins (`width_of` in `r2_ladder.py`). The paper divides by B. The stored results were not
scored again for this: every width was multiplied by sqrt((B-1)/B), observable by observable, and
the macros were made again from the rescaled files. This folder holds that code as it ran on the
Symmetry cluster at Perimeter in November and December 2026, in the folder
`/mnt/beegfs/bassi/reweighting/lmx_runs/stats`, with one check of what a width means in percent.
`docs/REPRODUCE.md` gives the commands in order. The scripts keep the cluster paths of that run.

| here | on the cluster | what |
|---|---|---|
| `make_farm_freshB.py` | `stats/make_farm_freshB.py` | the rescaling behind the paper's numbers |
| `make_farm_B.py` | `stats/make_farm_B.py` | its first version, not used for the paper |
| `stats_bias.py`, `stats_bias.sbatch` | the same names in `stats/` | per-bin and mean differences of the mixture at the held-out points |
| `farm_resel/REPOINTED.txt` | `stats/farm_resel/REPOINTED.txt` | the 18 results that `analysis/resel` replaced |

## The rescaling

`make_farm_freshB.py SRC DST` fills the folder DST with links to the files of SRC, except the
files that hold closure widths, which it writes rescaled. B is the `nbins_used` of a result for
each observable, the mean retained bin count, where the result stores it, and otherwise the bin
count of the binning (`DEF_B` in the script). It rescales the scoring results (each width per
point and per observable, the uniform-weight widths and the calibration checks, with the mean
recomputed from the points), the learning-curve widths (`widths_v2_*`), the Stage C map
(`valid_map_*`), `xp_null.json`, the WiFi diagnostics (`wifi_*_diag.json`) and the toy model
(`toy_final_K*.json`). Before it rescales a file, it recomputes every stored mean from the
per-point values and stops on a mismatch. It leaves out `rank_scan_final.json`, which
`kscan_collect.py` writes again from the rescaled results, and writes the list of rescaled files
to `RESCALED.txt` next to DST. With `--ident` the factor is 1, which checks that the farm alone
changes nothing. Files it does not know keep the B - 1 width: `gauss_ref_lin.json` is one, so the
`\Gauss*` macros are unchanged.

On the cluster it made three farms, each with the same 231 rescaled files:

- `oos/farm_fresh/output` (`analysis/oos`) into `stats/farm_freshB/output`, the paper's numbers of
  commit ed00d17;
- the same with `--ident` into `stats/farm_freshI/output`, whose macros equal those of
  `oos/numbers_test_fresh.tex`;
- `stats/farm_resel/output` into `stats/farm_reselB/output`, the paper's numbers since the
  photon-free selection.

`stats/farm_resel/output` is `oos/farm_fresh/output` with the 18 results of `REPOINTED.txt`
pointing at `resel/rescore/results` (`analysis/resel`). The command that built it is not recorded.

`make_farm_B.py DST` is the first version. It reads the laptop copy of the published results,
`~/BDistcrete/analysis/output`, does not check the stored means, and leaves the WiFi diagnostics
and the toy model alone.

## What a width means in percent

`stats_bias.py` reweights the reference with `MIXGEOV3S9` (export, mean of the members,
calibration constant 1) to each of the 48 held-out points of the pooled strict test
(`data_stagePURE17_v3_h400`, the comparison half of 400,000 events). It stores the per-bin
densities and errors of the six observables of Table 1 and the means of seven quantities, the six
and the charged multiplicity, in `out/bias_<task>.npz`. `stats_bias.sbatch` runs it from the run's
folder. Its header says eight array tasks. The run, job 616532, had four, and the log of task 0
lists every fourth point. This run used the pooled events of the published strict test. The script
that turned these files into the percentages of the paper (`\WidthBinPercent`,
`\WidthMeanPercentMin`, `\WidthMeanPercentMax`, in `review_numbers.tex`) is not in this folder.
