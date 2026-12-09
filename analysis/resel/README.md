# Checkpoint selection with the photon-free observables

A training saves checkpoints and keeps the one whose closure width on the
stop half of the held-out runs is closest to one. The published trainings measured that width with
the observables that include the photons radiated by the beams, while every width the paper
reports leaves them out. This folder trains every network the paper quotes again, with its recipe
and seed, and chooses the checkpoint with the photon-free observables (`BEAM_PHOTONS=remove`). Only
the choice can move: training is bitwise reproducible, so the new trainings pass through the
published checkpoints. The networks whose choice moves are then scored again.

The code ran on the Symmetry cluster at Perimeter in December 2026, in the folder
`/mnt/beegfs/bassi/reweighting/lmx_runs/resel`. `docs/REPRODUCE.md` gives the commands in order.
The scripts keep the cluster paths of that run.

| here | on the cluster | what |
|---|---|---|
| this folder | `resel` | the list of trainings, the training job and its checks |
| `code/` | `resel/code` | the training code |
| `rescore/` | `resel/rescore` | the scoring of the networks whose choice moves |
| `release_E/` | `resel/work/release_E` | `package_E.sbatch`, which packaged the released `E` again at its new checkpoint (`docs/REPRODUCE.md`, "`E` packaged again") |

## Training and checks

- **The list.** `make_specs.py` writes `specs.txt`, 77 trainings with the recipes of
  `train_p2.sbatch`, `train_mixgeo.sbatch`, `kscan_submit.sh` and `widebox_submit.sh`, longest
  first. The paper quotes 79 networks. The other two, `MIXGEOV3S9` and `MIXP2v3fullcat0`, had been
  trained again in `lmx_runs/arch` as `FAC324s0` and `CAT324s0`, whose code is not in this
  repository.
- **Training.** `train_resel.sbatch` trains the network of one line of `specs.txt` per array
  element, on one H200, in `resel/work`. That folder holds links to the files of the run's folder
  `lmx_runs/maxent_code` and copies of `code/r2_ladder.py` and `code/stage_mixture.py`, since
  Python puts the folder of the real script on its path. A preempted element is requeued and
  continues from its last checkpoint. After training, the job runs `check.py`.
- **Checks.** `check.py` compares the new choice with the published one. At the published step it
  compares the new photon-free stop width with the published photon-free stop width at calibration
  constant 1, to 1e-4 relative. When the new choice is the published step, it compares the weights
  bit for bit and, if they are equal, removes the new run's large exports. It writes
  `output/check_<name>.json`, and `checks.py` prints one line per check. Of the 77, 68 choose the
  published checkpoint, and all 68 are bit for bit the published networks. Nine choose another, all
  factorized: `p2v3full_E_fac_s0`, `p2v3K{12,16,32,45}_E_fac_s0`, `p2aug_B_fac_s{1,2}`,
  `p2augK8_B_fac_s0` and `p2augK16_C_fac_s0`. The stop-width comparison passes for those nine and
  for 54 of the 68. For 13 of the 68 there is no published photon-free width at calibration
  constant 1 to compare with. For `p2wb18single_W_fac_s0` the widths differ by 6.4e-3, while the
  network is bit for bit the published one.
- **Selection with the expected width.** `selection_pf.py` reads the stop widths of the new
  trainings and of the two of `lmx_runs/arch`, and chooses again with the expected no-difference
  width as the target instead of one (`resel/selection_pf.json`). All eight mixture trainings keep
  their checkpoint. It is the photon-free version of `analysis/oos/scripts/selection.py`.

## code

`stage_mixture.py` is byte for byte `analysis/stage_mixture.py`. `r2_ladder.py` is
`analysis/r2_ladder.py` with additions made for the runs of `lmx_runs/arch`:

- `ARCH_TIME=1` prints the wall time of the training steps (logging only);
- two more mixture networks, `concat_geometric_sep` (one DCTR network per generator) and
  `concat_late_geometric` (late fusion), added to `MIXTURE_KINDS` and `CONCAT_KINDS`, with the
  classes `ConcatGeoMixtureSep` and `LateGeoMixture`, and branches taken only for late fusion;
- `ARCH_DUMP_CTRL=<file>` writes per-run controls after scoring;
- `ARCH_NO_REF=1` skips writing the reference bundle `output/models/<tag>_ref.npz`.

`train_resel.sbatch` sets `ARCH_NO_REF=1` and uses the networks of the paper, so for these
trainings the only change in effect is that no reference bundle is written.

## rescore

- `make_lines.py` reads `specs.txt` and the checks. For every network that is not bit for bit the
  published one, it copies each scoring line of the published network: the standard test of
  `symmetry/rerun/specs/std_{fac,cat}.txt`, the fresh-only strict test of
  `analysis/oos/scripts/lines_{fac,cat}.txt`, and the 48 independent points of
  `lmx_runs/fresh/tasks/lines_{fac,cat}.txt`. It points `MODEL` at the retrained network and, for a
  standard test, `TRAINED` at its training record. It skips the Orig sets and the controls of the
  independent points. One group per network.
  `lines_fac.txt` holds the nine groups, 20 lines: standard and strict for each network, and for
  `p2v3full_E_fac_s0` also its two lines of the independent points. No DCTR network moved.
- `array_rescore.sbatch` scores one group per array element, each line with `score_resel.sh`.
  `score_resel.sh` is a copy of `lmx_runs/fresh/scripts/score_fresh.sh`, with the logic of
  `symmetry/rerun/score_p2_lmx.sbatch`, at calibration constant 1. It accepts only a retrained
  network of `resel/work` and writes `rescore/results/<name>.json`. It runs the scorer of the run's
  folder, the `r2_ladder.py` and `stage_mixture.py` of `analysis/`.
- `cmp_resc.py` prints the width of each new result next to the old one.

The code of `lmx_runs/fresh` (the 48 independent points) is not in this repository. Its results
are not in Tables 1 and 2.
