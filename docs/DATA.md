# Data: the reference sample, network exports and event samples

The git repository holds the scripts, small inputs, the released networks in `analysis/release/`,
the result files of the paper's run in `analysis/output/`, and the reference samples of the two
mixtures with the paper's thrust calculation in `deposit/`. The event samples, the full network exports and
the large npz files of the run are too large for git. This file lists those that the paper needs,
and what reads each one. Paths are relative to `analysis/`, except those that start with `gen/` or
`deposit/`, which are relative to the top of the repository.

## In the repository: the reference samples of the mixtures and the thrust calculation

| file | bytes | what | read by |
|---|---|---|---|
| `reference_MIX17.npz` | 865,346,461 | the 1,149,840 reference events of the seventeen-parameter mixture, released as `MIX17`: the event vectors its head reads, the per-event observables without the photons radiated by the beams, and the run and the generator of every event | in `analysis/release`: `examples/reproduce_paper.py --stage MIX17` with `--reference`, `generator_band.py` and `learning_band.py` with `--reference-file`, `tests/test_mixture.py`, `tests/compare_directlib.py`, and the code of `IMPOSE.md` and `REFERENCE.md` |
| `reference_MIX26.npz` | 1,405,945,988 | the 1,724,760 reference events of the twenty-six-parameter mixture of Sherpa, Herwig and Pythia, released as `MIX26`, with the same fields | in `analysis/release`: `examples/reproduce_paper.py` with `--reference`, `tests/test_mixture3.py`, and the code of `IMPOSE.md` and `REFERENCE.md` |
| `targets_thrust_nlo.npz` | 30,098 | the archived conditional part of the NNLL+NLO thrust calculation: its 14 moments in the window 0.05 ≤ τ < 1/3, their covariance and its variations | `gentune.maxent.load_targets` |
| `targets_thrust_rate_shape.npz` | 11,080 | the current conditional moments, covariance and paired window-rate variations | `gentune.maxent.load_targets` |

All are in `deposit/`, with `build_reference.json` and `build_reference_MIX26.json`, the records
of the builds of the reference samples, and `SHA256SUMS`, their checksums. With the reference
samples, a clone of the repository downloads about 2.3 GB. GitHub refuses files over 100 MB, so
the samples are stored in 19 and 30 parts. `analysis/release/REFERENCE.md` describes the files. With numpy alone, and without any of
the files below, they reproduce the paper's central predictions with their bands
(`analysis/release/README.md`). To join the parts, copy the targets files and check all checksums, from the
top of a checkout:

```bash
cd analysis/release
cat ../../deposit/reference_MIX17.npz.part-* > reference_MIX17.npz
cat ../../deposit/reference_MIX26.npz.part-* > reference_MIX26.npz
cp ../../deposit/targets_thrust_*.npz .
grep -v build_reference ../../deposit/SHA256SUMS | shasum -a 256 -c
```

`shasum` must print OK for every listed file (on Linux, write `sha256sum -c` in place of
`shasum -a 256 -c`). `SHA256SUMS` also lists the two build records, which stay in `deposit/`, so
`grep -v` leaves their lines out. The files are then in `analysis/release`, where the commands
look for them, and git ignores them. The joined files take another 865 MB and 1.4 GB of disk. To
join only one sample, skip the other `cat` line and check that sample alone, for example with
`grep reference_MIX26.npz ../../deposit/SHA256SUMS | shasum -a 256 -c`. If a line says FAILED, do
not use that file: run the lines again, and if it fails again, clone the repository again. Then,
still in `analysis/release`:

```bash
python examples/reproduce_paper.py --reference reference_MIX26.npz --targets targets_thrust_rate_shape.npz
python examples/reproduce_paper.py --stage MIX17 --reference reference_MIX17.npz --targets targets_thrust_rate_shape.npz
```

## At Zenodo: the event samples and trained networks

The files below are not public yet. The event samples, the trained networks, their parameter tables and
the stored outputs of the three-generator mixture will be archived at Zenodo with the paper, in three
records of under 50 GB with a guide, and until then they are available on request from the authors.
The stored outputs of the other networks are not archived. The archive's `load_network.py` gives them
from the events and the network. They are needed to redo the result files of the
paper's scripts (`docs/REPRODUCE.md`).

The run behind the paper's numbers read them on the Symmetry cluster at Perimeter, with two changes
it made itself. It fitted the calibration constant of every network again
(`output/temperature/<tag>.json`) and wrote the new value into the exports it read. And it read
every event shape, and the per-event observables of every reference sample, without the photons
radiated by the beams: from copies of the data folders, `<folder>_nb`, and from refreshed reference
samples, each listed with its sha256 in `output/bundle_rule.json`. The particle files, which the
networks read, are the same in both. The paper's numbers were later scored again with the
calibration constant fixed at 1 (`docs/REPRODUCE.md`). `docs/REPRODUCE.md` says how the copies were made. Only
`trunc_frac.py` reads the original shape files, because it counts the particles the networks read,
the beam photons included.

### Network exports

Each model has these files in `output/models/`: `<tag>_cond.npz` (the parameter networks, the
calibration constant and the stored event functions a(Φ) of the reference events),
`<tag>_trunk.pt` (the saved members), `<tag>_fitsplit.npz` (the events of every run set aside from
training) and its reference sample `<tag>_ref.npz`, with the particles of every event. The mixture
also has `<tag>_ref_v2_slim.npz`, the per-event observables of its reference events, which
`rebuild_ref_lowmem.py` makes from `<tag>_ref.npz`.

| files | what | read by |
|---|---|---|
| `output/models/MIXGEOV3S9_*` | the seventeen-parameter mixture, first ensemble, released as `MIX17` | `three_bands.py`, `theory_variations.py`, `band_checks.py`, `envelope_test.py`, `check_linear_mix.py`, `wifi_fit.py`, `wifi_diag.py`, `wifi_coverage.py`, `fig_closure_mix.py`, `bench_cost_final.py`, `package_release.py`, `release/tools_build_reference.py` |
| `output/models/MIXGEOV3S9_ref.npz` | its reference sample with the particles of every event | `bench_cost_final.py`, `package_release.py`, `release/tools_build_reference.py` |
| `output/models/MIXGEOV3S9s1_*`, `output/models/MIXGEOV3S9s2_*` | the second and third ensembles of the mixture | `three_bands.py`, `wifi_*.py`, the strict test of Table 2 |
| `output/wifi_<tag>_basis_rebuilt.npz`, for `MIXGEOV3S9`, `MIXGEOV3S9s1`, `MIXGEOV3S9s2` and `MIXGEOV3M8S9` | the basis functions of the learning band on the events set aside for the fit and on the held-out runs, with the held-out observables without the beam photons, written by `wifi_embed.py` in the jobs `lmx_wifi*`, starting from the basis that the network's training wrote (`docs/REPRODUCE.md`, Trained models), which the run reads as `output/published/wifi_<tag>_basis.npz` | `wifi_fit.py`, `wifi_diag.py`, `wifi_gensplit.py` |
| `output/models/E_P2v3fullfac0_*`, `output/models/F_P2v3fullfac0_*` | Stage D (Sherpa) and Stage E (Herwig), first ensemble, released as `E` and `F` | `package_release.py`, `make_stage_table.py`, `precision_gap.py`, `closure_vs_distance.py` |
| `output/models/C_P2augfullfac0_*` | Stage C, first ensemble | `eval_valid.py` (Fig. 3), `single_members.py` |
| `run/output/models/MIXG3X9s0_*`, `MIXG3X9s1_*`, `MIXG3X9s2_*` in `$P` | the twenty-six-parameter mixture of Sherpa, Herwig and Pythia, three ensembles; the first is released as `MIX26` | the three-generator chain of `analysis/g3` (`docs/REPRODUCE.md`, Three generators) |
| `app/output/wifi_G3X9s0_fit.npz` in `$P` | the learning-band fit of the first, released as `models/MIX26_wifi.npz` | `app/chain_rate.sbatch`, `app/chain_env.sbatch` |

The other models of Table 2 and of the learning curve have the same files under their own tags
(`docs/REPRODUCE.md`, Trained models). `$P` is `/mnt/beegfs/bassi/reweighting/lmx_runs/pythia`, the folder of the
three-generator run on Symmetry.

### Event samples

Each run is two files, `particles_full_<run>.npz` (the particles the networks read) and
`shapes_run_<run>.csv` (the event shapes the closure tests compare), and every run has
8 × 10^4 events unless stated.

| folder | what | read by |
|---|---|---|
| `data_stagePURE17_v3/` | the 720 training runs of Stages D and E (352 Sherpa, 368 Herwig) and their 48 held-out points, with `meta.json` | the training of Stages D and E and of the mixture, the standard test, `fig_closure_mix.py`, `trunc_frac.py` |
| `data_stagePURE17_v3_h400/` | the same with every held-out run at 4 × 10^5 events, the run and its four extensions | the strict test, `wifi_coverage.py`, `make_stage_table.py`, `closure_vs_distance.py` |
| `gen/data_abc/` | Stages A to C: the training runs of the designs `gen/designs/stage{A,B,C}_design_aug.csv` and their 16 held-out runs | the training of Stages A to C, `eval_valid.py`, `xp_null.py`, `single_members.py`, `trunc_frac.py` |
| `gen/data_abc_blind/` | twelve further fresh runs of Stage C, 6950 to 6961 | `eval_valid.py` (Fig. 3) |
| `gen/data_abc_ext/k1/` to `k4/` | four extensions of each of the 16 held-out runs of Stages A to C | `make_abc_strict.py`, which builds `data_abc_h400/` for the strict test of Stages A to C |
| `gen/data_widebox/` | the runs of the wide coupling scan | the trainings of that scan; runs 9000 and 9010 are also the data of the PFN cross-check |
| `data/data_p_nb/`, `data/data_p_f320_nb/` in `$P` | Stage P (Pythia): its 360 training runs and 24 held-out runs, and the 24 held-out points with their four extensions merged, 320,000 events each | `build_p.sbatch` (`WHAT=std` and `WHAT=pf320`), which writes them and the two folders below |
| `run/data_g3_nb/` in `$P` | the 1080 training runs of the three generators (the 720 of the mixture above and the 360 of Stage P) and their 72 held-out runs | the training of the three-generator mixture |
| `run/data_g3_f320_nb/` in `$P` | the 72 held-out points with 320,000 fresh events each, the four extensions of every held-out run | the closure of the three-generator mixture (Sec. 4), `analysis/g3/release/stage_table_g3.py` |

### The samples of the convention factors

`conventions/factors.json` carries a prediction from the hadron level of these samples to that of a
measurement. `conventions/make_factors.py` measured it on four samples of each generator at its
default tune, kept as per-event tables (`conventions/README.md`). They are in the first Zenodo record.

### The npz files of the paper's run

The run wrote its results into `output/`. Its json files, `numbers/numbers_lin.tex`, the figures in
`figs/` and its npz files up to 12.5 MB (`three_bands_<tag>_lin.npz`, `fig_closure_mix.npz`,
`toy_final_*.npz`, `wifi_<tag>_fit.npz` and `envelope_test_MIXGEOV3S9_<box>_lin.npz`, the draws of
the comparison with 2000 variations for the boxes `tune`, `full`, `tune_sherpa`, `tune_herwig`,
`full_sherpa` and `full_herwig`; about 75 MB in all) are in the repository, in `analysis/output/`,
so `phase2tools/make_numbers.py` gives the paper's macros from them alone. In a clone, run it with
`NUMBERS_TEST=1`: its checks that tie the inputs to the run's folder on Symmetry do not apply there,
and it marks its output TEST ONLY, with the same 615 macros (Nov 8). Its four large npz files, 4.3 GB in all, are
not: `wifi_<tag>_basis_rebuilt.npz` for `MIXGEOV3S9`, `MIXGEOV3S9s1`, `MIXGEOV3S9s2` and
`MIXGEOV3M8S9`, 0.6 to 2.4 GB each, the basis functions of the learning band (Network exports,
above). Nor are its caches, the per-event observables in `output/pobs/` and the network outputs in
`output/logitcache/`, which the jobs rebuild.

They are available on request like the files above.

### Other trainings and samples

The second and third ensembles of Stages A to E, the DCTR networks, the baseline of the paper
that appends the parameters to every particle (`<S>_P2<tag>cat<k>_concat.pt`), the trainings of the scan of the
number of terms and of the wide coupling scan, and their data sets, belong to the archive as well.
The further training runs of the learning curve are not kept. Their designs,
`gen/designs/stage{E,F}_design_v4.csv`, and the seeds regenerate them (below).

### Regenerating the samples

Every sample can be regenerated with the scripts and designs in `gen/` (`gen/README.md`). The run
number is the generator seed, so a run is fixed by its number and its parameter point. The one
exception is run 32077, generated with seed 5032077 (`gen/designs/seed_overrides.csv`). The four
extensions of a held-out run use the seeds run + k × 10^6, k = 1 to 4. Stages A to D and the wide
coupling scan use Sherpa 3.0.4, Stage E uses Herwig 7.3.0 and Stage P Pythia 8.317, all pinned CVMFS builds
(`analysis/release/generators/README.md`). The HepMC files are not kept. Each run is extracted to
the two files above by `extract_particles_full_flavor.py` and `compute_shapes_only.py`, and
`make_dataset_v3.py` links the runs of Stages D and E into the data sets of the mixture. The
photon-free copies were made from those files by the scripts in `photon_free_data/`.

## Earlier drafts

The data of earlier drafts, which the paper does not read, are described in the git history:
`git show 1d66811:docs/DATA.md`. Their result files are in `analysis/output/` at commit 98c0421.
