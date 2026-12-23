# indepall: independent points for every row of Tables 1 and 2, and Fig. 3

Held-out points are not used for training, but some of their events help select the network. This folder gives every model
of Table 1 a set of independent points, which played no role in training or selection, and scores each model's own networks
there. On the cluster it lives in `/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall` (`$IA`); the scripts keep the
cluster paths.

| row | independent points | where they come from |
|---|---|---|
| A | 12, runs 46000-46011 | new, `scripts/make_design_abc.py` (Latin hypercube over the box, farthest from every existing run) |
| B | 12, runs 46100-46111 | new, the same |
| C | 12, runs 6950-6961 | the paper's points of Fig. 3; k = 0 existed, k = 1..4 new |
| D | 24, runs 7900-7923 | `lmx_runs/fresh` (scrambled Sobol points, uniform over the box) |
| E | 24, runs 8900-8923 | `lmx_runs/fresh` |
| P | 24, runs 40500-40523 | `g3sec3/indep` |
| mixture | 72, all of D, E and P | `g3sec3/indep` |

Every point has five runs of 80,000 events (seed = run id + k·10^6, k = 0..4).

## Convention

That of Table 2: runs k = 1..4 (3.2·10^5 events, the scorer reports on a random half, 1.6·10^5), calibration constant 1,
widths divided by B (`sqrt((B-1)/B)` per observable), the mean over points of the mean over the model's observables (four for
A, five for B, six from C on), then mean and standard deviation over the three networks of Table 2's row.

## Result

| row | points | independent | held-out (Table 2) | difference over points | uniform, independent | uniform, held-out |
|---|---|---|---|---|---|---|
| A | 12 | 1.130 (0.007) | 1.115 (0.020) | +0.015 ± 0.048 | 5.4 | 5.3 |
| B | 12 | 1.195 (0.028) | 1.196 (0.011) | -0.001 ± 0.069 | 11.7 | 10.8 |
| C | 12 | 1.106 (0.070) | 1.094 (0.058) | +0.012 ± 0.062 | 6.4 | 6.4 |
| D | 24 | 1.103 (0.005) | 1.035 (0.018) | +0.068 ± 0.037 | 11.0 | 10.3 |
| E | 24 | 1.191 (0.020) | 1.124 (0.004) | +0.067 ± 0.074 | 14.1 | 12.2 |
| P | 24 | 1.079 (0.017) | 1.075 (0.003) | +0.005 ± 0.026 | 10.1 | 10.9 |
| mixture | 72 | 1.167 (0.019) | 1.120 (0.020) | +0.047 ± 0.030 | 12.2 | 11.5 |

In brackets the spread over the three networks; the error of the difference is from the spread among points
(`why_f320.py`). Eight of the 24 held-out points of D and of E lie in the inner part of the box, the other sixteen are
uniform like the independent ones and entered the selection in the same way. Against those sixteen the difference is
+0.051 ± 0.042 for D, -0.002 ± 0.089 for E and +0.019 ± 0.034 for the mixture. So the inner points account for the
difference of E and for about half of the mixture's. For D they account for a quarter, and the rest is within 1.2 standard
deviations: neither a selection effect nor its absence is established there.

Stage C (Fig. 3): the baryon count averages 1.44 and its residual tends to grow toward the edges of the box (|z| 1.4 at the
five inner points, 2.7 at the seven outer ones, Spearman 0.57, p = 0.06). Its width also differs between the three networks
(1.45, 1.78, 1.09).

## Pipeline

1. `make_design_abc.py`, `gen_batch_ind.sbatch` (`gen_one_ind.sh`), `build_ind.py`: the new runs of A, B and C, photon-free
   shapes, one merged file of five runs per point.
2. `build_f320.py`: runs k = 1..4 of every point (`f320_nb`, 25 GB, deleted after the scoring; three minutes to make
   again) and the test sets that link to them; `make_run_g3.sh` for the mixture.
3. `make_lines.sh` writes the scoring lines (`tasks/lines_f320*.txt`). `score_array.sbatch` runs A to E (`score_ind.sh`) and P
   (`score_p_ind.sh`), `score_g3.sbatch` the mixture (`tasks/score_g3.txt`), all on CPU nodes.
4. `collect_f320.py`: `results.json` (the macros) and `summary.md`. `why_f320.py`: `why_f320.json`.
5. Fig. 3: `map_c.sbatch` (`eval_valid.py` for the three Stage C networks, `xp_null.py`), `post_map.py` (division by B, average
   over the networks), `fig3.sbatch` (`figs_r8.py map`).
6. `make_overlay.py`: the macros as an overlay on the paper's numbers, old against new. `phase2tools/make_numbers_g3.py`
   gives the same values from the copies in `analysis/output_g3_G3X9s0N6000/G3X9s0N6000/inputs/g3sec3/indepall/`, except ten
   macros that only the overlay defines (`AccFinal*Indep*`, `IndepLargeNb*`, `MapBaryonZOverTwo{Near,Far}`,
   `MapBaryonWidth*`).

`JOBS.tsv` lists the Symmetry jobs.

## Controls

- Table 2's seven rows, recomputed with this code from their files, give the published mean, spread and uniform width.
- The mixture's first network scored again on Table 2's held-out set: 4e-4 per point at most.
- Fig. 3's evaluation against the scorer: at the held-out points against Table 2's files, at the independent points against
  this folder's, all three networks within 9e-4 (`eval_valid.py` rounds to 1e-3).
- From the earlier pass (`results_h400.json`): A s0, B s1, D s0, P s0 on their held-out sets, C s0 on the k = 0 runs, D and E
  at their independent points against `lmx_runs/fresh`. Six agree exactly, five to 1.1e-3 per point; those ran on other
  processors or through another code path.

## Details

- Stage P: the scorer normalizes each parameter by the minimum and maximum over the design file, and one independent point has
  ptmin = 0.79961, above the design's 0.79830. The design file stays the published one, and `ladder_pheld.py` replaces the
  held-out runs after the models are registered.
- Stage C: the export of the second network carries T = 1.05. `map_c.sbatch` evaluates a copy with T = 1, as in Table 2.
- The check run 6950 gives the stored particles exactly and its photon-free shapes to 8e-16.
- An earlier pass (`collect_ind.py`, `results_h400.json`, `summary_h400.md`) used all five runs, 2·10^5 report events.
