# Sec. 3 and the appendices at three generators

Since December 2026 the paper's mixture is the one of Sherpa, Herwig and Pythia everywhere: the
mixture rows of Tables 2 and 3, Stage P (Pythia alone) next to Stages D and E, Figs. 5 and 7,
and every mixture number of Sec. 3 and the appendices. This folder holds the code of the runs that
made those numbers, as it ran on the Symmetry cluster at Perimeter on December 10 to 13, 2026, in
`/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3` (`$S` below). The networks are the paper's
three-generator trainings G3X9s0, G3X9s1 and G3X9s2 (`../scripts/train_p.sbatch`, `MODE=g3`).
As in the rest of `analysis/g3`, the scripts keep the cluster paths of that run.

The numbers come from four parts, `misc`, `indepall`, `dctr` and `nconv3`. Each writes a `results.json`,
a dict `{"macros": {name: {"value", "source", ...}}}` that names, for every number, the files it came from.
The four files are in `analysis/output_g3_G3X9s0N6000/G3X9s0N6000/inputs/g3sec3/<part>/results.json`,
and `analysis/phase2tools/make_numbers_g3.py` turns them into the paper's `numbers_g3.tex` (Build,
below). Since December 23, `indepall` replaces `indep` there: it puts every independent-point number in
Table 2's convention (runs k1..k4); `indep/results.json` stays as the record of the earlier test.

| here | on the cluster | what |
|---|---|---|
| `dctr/` | `$S/dctr` | conventional DCTR and late fusion on the mixture, DCTR on Stage P, the reference-size test, the cost (Sec. 3.5, Fig. 7) |
| `nconv3/` | `$S/nconv3` | the learning band against the number of members (Sec. 3.3, App. A.3) |
| `indep/` | `$S/indep` | 24 new Pythia points, so that the independent-point test of Sec. 3.2 covers all three generators (all five runs; superseded by `indepall`, which reuses its points and scoring) |
| `indepall/` | `$S/indepall` | independent points for every row of Table 1 (Stages A to E, P and the mixture), each scored with its own networks in Table 2's convention, the column of independent points of Table 2, Sec. 3.2 and Fig. 3 (Dec 19 to 23; own README) |
| `indepcat/` | `$S/indepcat` | the DCTR column of Table 2 at the independent points, and the test of reweighting one generator's own sample (Sec. 2.3) |
| `misc/` | `$S/misc` | the other rows and sentences: Tables 2 and 3 for Stage P and the mixture, responses, truncation, the particle cap |
| `build/` | `$S/build` | the numbers and Figs. 5 and 7 from the four `results.json` (Fig. 3: `indepall/scripts/fig3.sbatch`) |
| `MAPCACHE.md` | `$S/MAPCACHE.md` | the cache of staged training data that let preempted trainings restart in a minute |

## dctr

`code/r2_ladder.py` and `code/stage_mixture.py` are copies of `../scripts/r2_ladder.py` and
`../scripts/stage_mixture.py` with the two three-generator DCTR heads added (`concat_geometric3`,
the parameters and a generator label appended to every particle; `concat_late_geometric3`, late
fusion, the parameters joined after the sum over particles), the per-point dumps of the scoring,
and two things that change no result: a resume file written every 2000 steps and on preemption,
and the map cache (`MAPCACHE.md`). A smoke test before every fresh training
(`jobs/smoke_one.sh`) checks that the report width of a short training equals its scoring;
`code/test_heads.py` checks the heads against a direct evaluation. Every training runs through
`jobs/train_g3dctr.sbatch`, which execs `jobs/g3dctr_body.sh`:

```bash
cd $S/dctr/jobs
for k in 0 1 2; do
  sbatch --export=ALL,NAME=G3CAT9s$k,MODE=g3cat,SEED=$k,STEPS=648000 train_g3dctr.sbatch    # DCTR, mixture
  sbatch --export=ALL,NAME=G3LATE9s$k,MODE=g3late,SEED=$k,STEPS=648000 train_g3dctr.sbatch  # late fusion
  sbatch --export=ALL,NAME=PCAT9s$k,MODE=pcat,SEED=$k,STEPS=324000 train_g3dctr.sbatch      # DCTR, Stage P
done
sbatch --export=ALL,NAME=PCATR9s0,MODE=pcat,SEED=0,STEPS=324000,NREF_TOTAL=574920 train_g3dctr.sbatch
```

The last line is the reference-size test: DCTR on Stage P with the mixture's 1597 reference events
per training run instead of 12,000. Each job trains, exports and scores on the standard and the
strict test. `jobs/submit_next.sh` submitted these from a queue file while fewer than six were
waiting; `JOBS.tsv` records every submission. The cost: `jobs/g3cost.sbatch` runs
`code/bench_cost_g3.py` on one H200 (the GPU points of Fig. 7, and the time per training step and
per closure check), and `jobs/bench_cpu.sbatch` on one CPU process with four threads (the CPU
points); both write `bench/bench_final_{cuda_12,cpu_4}_lin.json`. Then `jobs/summarize.sbatch`
(`code/summarize.py`, a second of numpy) writes `results.json`.

## nconv3

Two more ensembles of eight members, T3 and T4, and an eight-member ensemble M8 whose first four
members are those of G3X9s0, all with the G3X9 recipe (`code/train_m8.sbatch`, its training code
the one of `../scripts` with `code/preempt.patch` and `code/mapcache.patch` applied):

```bash
cd $S/nconv3
for o in 0 3000 4000; do sbatch --export=ALL,SEEDOFF=$o code/train_m8.sbatch; done
```

M8's members 0 to 3 came out equal to G3X9s0's, tensor for tensor. `code/nconv3_analyze.py`
(`code/analyze.sbatch`, on the specs of `specs/`) fits the learning band of every set of members,
from one to thirty-two, pooled from G3X9s0-2, M8, T3 and T4 (`members_*.json`):

```bash
sbatch --export=ALL,SPECS=specs/wave1.jsonl,OUTD=out/an code/analyze.sbatch
sbatch --export=ALL,SPECS=specs/wave2a.jsonl,OUTD=out/an code/analyze.sbatch
sbatch --export=ALL,SPECS=specs/wave2b.jsonl,OUTD=out/an code/analyze.sbatch
```

`code/truth.sh` and `code/nconv3_fresh.py` test each set's band at the 72 independent points of
`indep/`, `code/joint.sh` (`code/wifi_joint_cov.py`, `code/joint_app.py`) checks the joint
covariance of numerator and denominator, and `code/collect3.py` writes `results.json`. The
`code/diag_*.py` scripts look for the cause of the one Pythia event behind the mean loss of
App. A.3, which is why the paper quotes the median over points.

## indep

`scripts/make_design_indep.py` draws 24 Pythia points uniformly over the Stage P box, as far as
possible from every training and held-out point (`designs/indep_P.csv`, run ids 40500-40523). They
ran as the Pythia runs of `../scripts` (`scripts/gen_batch.sbatch`, `gen_pass_p.sh`,
`gen_one_p.sh`), five runs of 80,000 events per point. `scripts/build_indep.py all`
(`scripts/build.sbatch`) builds two test sets on the training runs of the mixture: the 48 new
Sherpa and Herwig points of the two-generator test with these 24, and the 72 held-out points.
`scripts/score.sbatch` scores G3X9s0-2 on both, and `scripts/analyze_indep.py` and
`scripts/finalize.py` write `results.json`; `check_*.py` are checks of the sets and of the
scoring against `lmx_runs/pythia`'s own.

## misc

`misc.sbatch` runs `resp_p.py` (the response of the closure observables to the Pythia
parameters, and the truncation) and `central_nch.py` (the 100-particle cap at the default point).
`tables.py` takes the rows of Tables 2 and 3 for Stage P and the mixture from the existing score
records of `lmx_runs/pythia`, `resp_fit3.py`, `means_noise.py` and `tune_ranges.py` the other
sentences, and `assemble.py` writes `results.json`. All run on a CPU in seconds to minutes.

## Build

With the four `results.json` in place, from a clone of this repository:

```bash
cd analysis
T=output_g3_G3X9s0N6000/G3X9s0N6000
INDIR=$T/rate_shape ENV_DIR=$T OUTDIR=/tmp/g3 THREE_TAG=G3X9s0 ENV_TAG=G3X9s0 \
  REVIEW_TEX=g3/app/inputs/review_numbers_published.tex python3 -B phase2tools/make_numbers_g3.py
```

writes `/tmp/g3/numbers_g3.tex`, the paper's file of that name (it needs only numpy and takes about a
second). It refuses an input it does not find, a value that two parts give differently, and any
macro of the text it did not write. `build/build.sbatch` runs the same on the cluster and then
`figs_g3.py coverage`, Fig. 5; `build/costfig.sbatch` runs `figs_r8.py cost` on the two benchmark
files, Fig. 7. Both take the analysis folder as `AN`.
