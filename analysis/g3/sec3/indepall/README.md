# indepall: independent points for every row of Table 1

Table 1 lists the models we test: Stages A, B, C (Sherpa), D (Sherpa), E (Herwig), P (Pythia) and the
three-generator mixture. Held-out points are not used for training, but some of their events help select
the network. This folder gives every row a set of independent points, which played no role in training
or selection, and scores each stage's own networks there. On the cluster it lives in
`/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall` (`$IA`); the scripts keep the cluster paths.

| row | independent points | where they come from |
|---|---|---|
| A | 12, runs 46000-46011 | new, `scripts/make_design_abc.py` (Latin hypercube over the box of Table 5, farthest from every existing run) |
| B | 12, runs 46100-46111 | new, the same |
| C | 12, runs 6950-6961 | the paper's blind points of Sec. 3.4 and Fig. 3; k = 0 exists, k = 1..4 new |
| D | 24, runs 7900-7923 | `lmx_runs/fresh` (the two-generator independent test) |
| E | 24, runs 8900-8923 | `lmx_runs/fresh` |
| P | 24, runs 40500-40523 | `g3sec3/indep` (the mixture's independent test) |
| mixture | 72, all of the above for D, E, P | `g3sec3/indep`, unchanged (`IndepMixFac`) |

Every point has five runs of 80,000 events (seed = run id + k·10^6, k = 0..4), as the strict test sets.
The scorer reports on a random half of each point (2·10^5 events) at calibration constant 1, the same as
the mixture's independent test. Each stage is also scored at its own held-out points with all five runs,
which is the comparison the paper makes for the mixture (`IndepHeldMixFac`).

## Pipeline

1. `scripts/make_design_abc.py` writes `designs/indep_{A,B,C}.csv` and `tasks/gen.txt` (168 runs and
   one check run, the paper's run 6950 k = 0 generated again).
2. `scripts/gen_batch_ind.sbatch` (`gen_one_ind.sh`) generates them with the pinned `gen_stageABC.sh`.
3. `scripts/build_ind.py`:
   - `nbcheck`: the regenerated run 6950 must equal the stored one, particle by particle, and its
     photon-free shapes must equal the stored ones;
   - `all`: photon-free shapes of every run, merge k = 0..4 per point, and the test sets
     (`sets/abcind_h400_nb`, `sets/abcblind_k0_nb`);
   - `psets`: the Stage P sets (`sets/pind_h400_nb`, `sets/pheld_h400_nb`) and the checks of the
     Stage D and E design files of `lmx_runs/fresh`.
4. `scripts/make_lines.sh` writes the scoring lines (`tasks/lines_*.txt`), and `scripts/score_array.sbatch`
   runs them on CPU nodes: `score_ind.sh` for A to E, `score_p_ind.sh` for P (its published scores ran on one
   H200; no H200 was free, and the scoring needs none: every random choice uses numpy with fixed seeds).
5. `scripts/collect_ind.py` writes `results.json` and `summary.md`.

## Details

- Stage P: the scorer normalizes each parameter by the minimum and maximum over all rows of the design
  file. The independent Pythia points are spread over the nominal box of `P_meta.json`, and one has
  ptmin = 0.79961, above the design's largest value (0.79830). Appending them to the design file would
  change the normalization the network was trained with. So the design file stays the published one,
  and `scripts/ladder_pheld.py` runs the same `r2_ladder.py` (checked by md5) with the held-out runs
  replaced after the stages are registered, as `LADDER_HELD_CSV` does for Stages A to C.
- Stage C: the paper's number (Sec. 3.4, Fig. 3) uses only k = 0 of the twelve points and one network
  (4·10^4 report events, seed 0). Here all five runs and three networks are used, as for the other rows.
  A control scores seed 0 on the k = 0 runs and must reproduce the per-point widths of the paper's map.
- The check run 6950 gives the stored particles exactly. Its photon-free shapes agree with the stored ones
  to 8e-16 but not byte for byte: the stored ones were recomputed from the photon-free event, `nb_fresh`
  (as in `lmx_runs/fresh`) subtracts the photons' share from the stored values. The check asks for 1e-12.

## Controls

Each must reproduce a published result, point by point (`collect_ind.py`, section Controls of `summary.md`):
A s0, B s1 and D s0 on their published strict sets, P s0 on its strict set, C s0 on the k = 0 blind runs,
and D and E at their independent points against `lmx_runs/fresh`'s own scores. All do: six exactly, five
to 1.1e-3 per point and 1.2e-5 in the mean. Those five are the networks retrained by the photon-free
selection (B s1, D s0; their published scores ran on Intel nodes, these on AMD), P s0 (published on an H200,
here on a CPU) and C s0 (published by `eval_valid.py`, which evaluates the same network by another route);
the inputs are the same events, so floating-point arithmetic is what differs.

## Result

`summary.md` (and `results.json`, copied to the folder below):

| row | points | independent | held-out, all five runs | Table 2 strict |
|---|---|---|---|---|
| A | 12 | 1.068 (0.011) | 1.165 (0.016) | 1.115 (0.020) |
| B | 12 | 1.198 (0.047) | 1.195 (0.012) | 1.196 (0.011) |
| C | 12 | 1.154 (0.072) | 1.078 (0.067) | 1.094 (0.058) |
| D | 24 | 1.123 (0.018) | 1.062 (0.014) | 1.035 (0.018) |
| E | 24 | 1.244 (0.030) | 1.191 (0.011) | 1.124 (0.004) |
| P | 24 | 1.083 (0.021) | 1.058 (0.010) | 1.075 (0.003) |
| mixture | 72 | 1.20 | 1.14 | (Table 2) |

The mixture row is `g3sec3/indep`'s (`IndepMixFac`, `IndepHeldMixFac`), unchanged.

## Conventions

As Table 2: widths divided by B (`sqrt((B-1)/B)` per observable), the closure width of a network is the
mean over points of the mean over the stage's photon-free observables (four for A, five for B, six from C
on), then mean and standard deviation over three trainings. The networks are those of Table 2's strict
factorized rows (`scripts/make_lines.sh` lists them).

`JOBS.tsv` lists the Symmetry jobs. The results are copied to
`analysis/output_g3_G3X9s0N6000/G3X9s0N6000/inputs/g3sec3/indepall/`.
