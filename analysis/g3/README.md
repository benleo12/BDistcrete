# Three generators: the code of the paper's mixture

The paper's mixture is the one of Sherpa, Herwig and Pythia, from Sec. 3 on. Its network, G3X9s0,
is released as `MIX26` (`analysis/release`). This folder holds the code of that mixture as it ran on
the Symmetry cluster at Perimeter in November and December 2026, in the folder
`/mnt/beegfs/bassi/reweighting/lmx_runs/pythia`. `docs/REPRODUCE.md` (Three generators) gives the
commands in order. The scripts keep the cluster paths of that run, as the two-generator scripts of
`analysis/symmetry` do.

| here | on the cluster | what |
|---|---|---|
| `scripts/` | `pythia/scripts` | the Pythia runs, the data sets, the training and the scoring |
| `designs/` | `pythia/designs` | the 384 Pythia parameter points (360 for training, 24 held out) |
| `app/` | `pythia/app` | the application: inputs, learning uncertainty, the bands of Sec. 5, App. C |
| `release/` | `pythia/run`, `pythia/run/release_g3` | the release of `MIX26` |
| `sec3/` | `g3sec3` | Sec. 3 and the appendices at three generators: DCTR, late fusion, the learning band against the number of members, the independent points, the cost (`sec3/README.md`) |

The numbers and the figures of the chapter are made on a laptop by `app/finish_g3.sh` from the
cluster's outputs, with `analysis/phase2tools/make_numbers_g3.py` and `analysis/figs_g3.py`.
`analysis/output_g3_G3X9s0N6000` holds what it wrote for the paper. The numbers of Sec. 3 and the
appendices come from the four `results.json` of `sec3/`, which `make_numbers_g3.py` reads from
`output_g3_G3X9s0N6000/G3X9s0N6000/inputs/g3sec3`.

## scripts

- **Pythia runs.** `make_design_p.py` writes the design, `make_tasks_p.py` the task files, and
  `gen_batch_p.sbatch` (or `gen_batch_h.sbatch`, `gen_batch_amd.sbatch` on other partitions) runs
  them through `gen_pass_p.sh`, `gen_one_p.sh` and `gen_stageP.sh`, Pythia 8.317 from CVMFS
  (`pythia_env.sh`) inside the EL9 container of `analysis/release/generators/README.md`.
  `pythia_ee.py` runs Pythia and writes the end-of-shower partons, `add_parton_tau.py` their
  thrust, and `filter_beam.py` drops the photons radiated by the beams before the event shapes.
  `analysis/release/generators/gen_stageP.sh` is the same script with its paths relative to its
  folder. `test_amd.sbatch` checked that a node of another partition could run the chain.
- **Validation of the setup.** `val.sbatch`, `val_one.sh` and `val_summary.py` compare Pythia at
  Monash with DELPHI (Rivet) and with Sherpa and Herwig at their default tunes; `val_h.sbatch` runs
  the same on CPUs of the H200 nodes. `gen_batch_tune.sbatch`, `gen_tune_p.sh`, `gen_tune_one.sh`,
  `tune_settings.py` and `tune_compare.py` place Pythia's built-in e+e- tunes inside the box.
- **Data sets.** `build_p.sbatch` runs `make_dataset_g3.py`: `data_p_nb` (Pythia alone),
  `data_g3_nb` (the 1080 training runs of the three generators and the 72 held-out runs) and
  `data_g3_f320_nb` (the same held-out points with 320,000 fresh events each, the strict test).
- **Training and scoring.** `train_p.sbatch` trains one network with the recipe of Table 2 and
  scores it on the standard and the strict test; `MODE=g3` is the three-generator mixture. It runs
  `r2_ladder.py` and `stage_mixture.py`, copies of `analysis/r2_ladder.py` and
  `analysis/stage_mixture.py` with the three-generator head (`geometric3`) and Pythia's stage
  added; every other module it imports is the one of `analysis/`. `smoke_g3.sh` is the smoke test
  of the three-generator head, and `collect_pythia.py` gathers the job states and the closure
  widths of every training into a summary. `mixg.py` is the first version of the G-generator
  pieces, which `app/g3lib.py` replaced.

## app

The thrust application of Secs. 4 and 5 and App. C at G = 3. `g3lib.py` holds what the scripts
share: the mixture of G generators, each generator's head at its corner of the shares, the
paper's Dirichlet prior on the shares, and the draws.

- `prep.sbatch`: the reference bundle of each export and the replay checks (`build_inputs.py`),
  and the convention factors with Pythia's (`make_factors_g3.py`, after recomputing Sherpa's and
  Herwig's from their samples). `valc.sbatch` and `valcd.sbatch` (with `pythia_ee_hist.py`,
  `valc_one.sh`, `valcd_one.sh`) make Pythia's samples in the DELPHI convention and without
  initial-state radiation, for the factors and for the check of `isr_check_g3.py`.
- `wifi.sbatch`: the learning-uncertainty basis, fit and covariance of one export
  (`wifi_embed_g3.py`, `wifi_fit_g3.py`, `wifi_diag_g3.py`). The fit of G3X9s0 ships as
  `analysis/release/models/MIX26_wifi.npz`.
- `chain_rate.sbatch`: the rate-and-shape predictions of Sec. 5 at 2000 points (`rate_shape_g.py`)
  and the moment checks (`review_g.py`). `chain_env.sbatch`: one box of App. C (`envelope_g.py`).
  Both end the prior of Herwig's shower coupling at 0.119 (`G3_PRIOR`, read by `g3lib.py`).
  `export_ref.sbatch` (`export_ref_g3.py`) builds a larger reference for an export trained on a
  smaller one; G3X9s0 was trained on its own 1597 events per run and needs none.
- `g3_closure.py`: the closure of the three trainings in the conventions of Table 2, written to
  `inputs/g3_closure.json`; its check on the published two-generator mixture reproduces
  `numbers.tex`. `cov_g3.sbatch` (`wifi_coverage_g3.py`): the learning band of the three trainings
  against the held-out runs, the test of Sec. 3.5, written to `output/wifi_coverage_<TAG>.json`, with
  a check that reproduces the published two-generator test. `check_g3.py`: checks of a finished chain (the 2000 points are the draws of the
  full box, the mixture at the centre of the triangle is the average of the generators, the
  moments of the prior). `val_g2.sbatch` and `compare_g2.py` run
  this chain on the released `MIX17` files and compare it with the paper's two-generator outputs:
  every array agrees to 1.8e-8 and the review numbers are equal.
- `finish_g3.sh`: the laptop end, described above.

`inputs/` holds the small inputs and records of the run: the convention factors
(`factors_g3.json`, copied to `analysis/release/examples/data/convention_factors_MIX26.json`), the
closure (`g3_closure.json`), the check without initial-state radiation (`isr_check_g3.json`), the
replay checks of the reference bundles (`replay_*.json`, `export_check_G3S9s0.json`), the moment
sets and DELPHI table that `review_g.py` reads (`variants.pkl`, a pickle holding a dict `V` of
twelve moment sets and a dict `delphi`), and the macros of the two-generator review that do not
depend on the mixture (`review_numbers_published.tex`). The reference bundles and the event
vectors, `inputs/reference_<tag>.npz`, are not in git; `analysis/release/REFERENCE.md` describes
the released one.

The scripts import `gentune` from `app/gentune`, here a link to `analysis/release/gentune`. The
paper's run used a copy of it as of commit 6e989ea, before the three-generator release; the later
changes add `MIX26` and leave the two-generator code as it was (`examples/reproduce_paper.py
--stage MIX17` passes).

## release

`package_release_g3.py` (`package.sbatch`) packages the export as `MIX26`, with `mixture_cfg.py`,
the copy of `analysis/mixture_cfg.py` that reads a three-generator data set.
`analysis/release/tools_build_reference_g3.py` (`build_ref.sbatch`) builds the deposit
`reference_MIX26.npz`. `stage_table_g3.py` (`stage_table_g3.sbatch`) measures the closure of
`MIX26` at the 72 held-out points and its float32 gap, for `analysis/release/STAGES.md`.
`make_paper_numbers_g3.py` writes `analysis/release/examples/paper_numbers_MIX26.json`, the
paper's numbers that `reproduce_paper.py --stage MIX26` compares with, from the rate-and-shape output
that `app/finish_g3.sh` fetched. `pyex_run.sbatch` made the Pythia example file of
`analysis/release/examples/data`.
