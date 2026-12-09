# Regenerating the training samples

These are the generator scripts, parameter designs and extraction code that produced the event
samples the released heads were trained on. Nothing here is needed to USE a head. It is here so
the samples can be rebuilt, and so the parameter that a run id corresponds to is on the record.

| file | what it is |
|---|---|
| `gen_stageE.sh` | one Sherpa run: write the card, generate, extract, drop the HepMC |
| `gen_stageF.sh` | the same for Herwig |
| `gen_stageP.sh` | the same for Pythia, the Pythia block of `MIX26` |
| `cvmfs_env.sh` | pinned generator environment, sourced by the Sherpa and Herwig scripts |
| `pythia_env.sh` | pinned Pythia 8.317 environment, from the same LCG view, sourced by `gen_stageP.sh` |
| `pythia_ee.py` | runs Pythia through its Python interface: the parton level first, whose end-of-shower partons it writes out, then the hadrons of the same event, as HepMC3 |
| `add_parton_tau.py` | adds the parton-level thrust to a Pythia particle file, from those partons, so it has the keys of the Sherpa and Herwig files |
| `filter_beam.py` | drops the photons radiated by the beams from a Pythia HepMC3 file before its event shapes (below) |
| `stageE_design.csv` | the Sherpa design, 96 training points and 8 held, 8 parameters |
| `stageF_design.csv` | the original Herwig design, 64 training and 8 held |
| `stageF_augment_design.csv` | 48 further Herwig points, added to fix the design's conditioning |
| `stageF_design_aug.csv` | the two Herwig files combined, 112 training points |
| `stageE_design_v3all.csv` | the Sherpa design of the released `E`: the points of `stageE_design.csv` plus 256 training and 16 held points from `gen/make_design_v3.py`, at the top of the checkout, 352 training and 24 held in all |
| `stageF_design_v3all.csv` | the Herwig design of the released `F`: the points of `stageF_design_aug.csv` plus 256 training and 16 held points, 368 training and 24 held in all |
| `stageP_design.csv` | the Pythia design of `MIX26`, 360 training and 24 held points, 8 parameters around the Monash 2013 tune |
| `extract_particles_full_flavor.py` | HepMC to the per-particle arrays the models read, every final-state particle but neutrinos |
| `compute_shapes_only.py` | HepMC to the event-shape table used for closure, without the photons radiated by the beams. Needs pandas, which the LCG view that `cvmfs_env.sh` sources provides |
| `compute_efps.py` | the HepMC parser and shape definitions the previous file imports, and the removal of those photons. Needs pandas too |

Each design row is `run_id, role, <the parameters>`. The run id is also the generator seed, so a
row fully determines a run. `role` is one of:

- `train`, a point the head was fitted on. 352 for Sherpa, 368 for Herwig and 360 for Pythia in
  the designs of the released networks, 96 and 112 in the earlier ones.
- `held`, a point kept out of training entirely, 24 per generator in the designs of the
  released networks and 8 in the earlier ones, which is what every closure number in
  `STAGES.md` is measured on.
- `scan_<parameter>`, a one-dimensional scan along a single axis with the other seven fixed at a
  single reference point, 5 points each. The reference point is not the centre of the box. These
  were used to look at how one knob moves an observable and are no part of training or of the
  closure numbers.

`stageF_augment_design.csv` holds only `train` rows, since it adds training points to an existing
design rather than being a design of its own.

## The container

The three generators come from CVMFS and are built for EL9. Run them in an EL9 container. The
original Perlmutter scripts instead pointed the loader at the host's `libreadline.so.7` under
the name `libreadline.so.8`, which worked because Herwig only uses readline for interactive
line editing, but it is not a recipe to hand anyone. Run the commands of this file from
`analysis/release/generators`, and keep the folder next to `gentune/`, whose rule for the photons
radiated by the beams the shape scripts read (below).

```bash
podman-hpc pull docker.io/library/almalinux:9
podman-hpc run --rm --network=none -v /cvmfs:/cvmfs -v "$PWD/..:/work" almalinux:9 bash -lc '
  cd /work/generators && ./gen_stageF.sh 8000 0.1060 0.5 3.2789 1.5575 0.8673 0.4678 0.2784 0.8960 80000'
```

The generator scripts source `cvmfs_env.sh` themselves, so there is nothing to set up by hand.
Nothing here reaches the network once the image is pulled, which is why `--network=none` is in
the command. `shifter` and `apptainer` work the same way given the same two bind mounts,
`/cvmfs` and your working directory, here `analysis/release`, so that `gentune/` is inside the
container too. Any EL9 base image will do. The only thing the container supplies is a userspace
the CVMFS builds were compiled against, and `almalinux:9` is simply the smallest one that has it.

`STAGEF_BASE`, `STAGEE_BASE` and `STAGEP_BASE` say where runs and extracted data go, defaulting
to the working directory. A Pythia run takes the eight parameters in the order of its design:

```bash
./gen_stageP.sh 9750 0.1365 0.5 0.68 0.98 0.335 0.217 0.081 0.5 80000
```

 Output is `data/particles_full_<rid>.npz` and `data/shapes_run_<rid>.csv`. The HepMC
file is deleted once both have been written, because at 80,000 events it is about 1.6 GB per run
and nothing downstream reads it again.

`cvmfs_env.sh` checks for unresolved libraries and refuses to continue if it finds any, so
running it on the wrong host fails immediately and says why rather than failing later inside an
integration step.

## The whole design at once

One run of 80,000 events takes a few minutes, and the runs are independent, so a design fits on
a single node. On Perlmutter the 77-run Herwig campaign took 23 minutes of wall time this way:

```bash
tail -n +2 stageF_design.csv | tr ',' ' ' | xargs -P 48 -L 1 bash -c '
  rid=$0; role=$1; shift 1
  ./gen_stageF.sh "$rid" "$@" 80000'
```

Run this inside the container, not outside it. The `shift 1` drops `role` and leaves `$0` as the
run id, which is why there is one shift and not two.

## Sample sizes and conventions

Training runs are 80,000 events, for all three generators. The held runs of `E`, `F` and `MIX17`
hold 400,000, the run itself and four more of 80,000 at the same point with independent seeds
(`gen/gen_one.sh`, at the top of the checkout), and the `n_held` column of their closure tables
reads 400,000 throughout. The mixture is trained on the runs of both generators, so its 48 held
points are the 24 of each. `MIX26` adds the Pythia runs, so its 72 held points are the 24 of each
generator. Its closure table reports on the four further runs of each held point alone, 320,000
events (seed the run id plus k times 10^6 for k = 1 to 4, `GEN_SEED` of `gen_stageP.sh`).
All three generators keep every hadron with `c*tau` greater than 10 mm undecayed. Herwig and
Pythia decay those by default and Sherpa does not, so `gen_stageF.sh` sets
`DecayHandler:MaxLifeTime` and `gen_stageP.sh` sets `ParticleDecays:limitTau0` and `tau0Max` to
match. A sample generated without those lines is not comparable with these.

## The photons radiated by the beams

The incoming e+ and e- radiate photons along the beam, and the generators write them into the
event record. The particle arrays keep them, because the networks were trained on every particle.
The event shapes leave them out, as every observable of the paper does: `compute_efps.py` (and
`compute_shapes_only.py`, which the generator scripts call) first builds each event's per-particle
features exactly as `extract_particles_full_flavor.py` stores them, finds the beam photons there
with the rule of `gentune/beam_photons.py` (`REFERENCE.md` describes it), and drops them before
every event shape, every EFP and the multiplicity `mult_total`. `--beam-photons keep` counts them,
as the shape files of an earlier draft did. Pythia writes them as the two remnants of the lepton
beams, exactly along the beam, so `gen_stageP.sh` drops them from its record with `filter_beam.py`
before the event shapes; its particle files keep them, as those of the other generators do.

The paper's runs were not generated again. Their HepMC files are gone, so their photon-free shapes
were computed from the stored features instead, as the value with the beam photons minus the
change their removal makes on momenta rebuilt from the features. That follows the removal from
the event record to first order: on the two example files of `examples/data` the two agree event
by event to 1.3e-5 or better in 1 - T, B_T and rho_H.

## What produced the released sample

Verified on 2026-09-21, inside the container described above:

- Herwig 7.3.0, ThePEG 2.3.0, Sherpa 3.0.4, all resolving every library from CVMFS with none
  taken from the host.
- CVMFS carries 88 separate builds of Herwig 7.3.0p1. The original script chose one with
  `ls -d '7.3.0p1-*' | head -1`, which is not a pin, since a build whose hash sorted earlier
  would have replaced it silently. `cvmfs_env.sh` pins a hash instead.
- The released sample was generated with build `18d2e`, and `cvmfs_env.sh` pins `c7a43`, which
  is the build the LCG_109 view itself selects. They differ in how GSL resolves: `18d2e` wants
  GSL 2.7 and took it from the host's `/usr/lib64` while LCG's GSL 2.8 was also loaded, so two
  versions of GSL were in one process, whereas `c7a43` loads GSL 2.8 alone.
- **The two builds were checked against each other rather than assumed equivalent**: 2000 events
  on the card of `gen_stageF.sh` at the box centre with seed 8000 give byte-identical HepMC, the same md5
  and the same 39,670,649 bytes. So the pinned recipe reproduces the released sample, and the
  duplicated GSL had no effect on the output.
- Pythia 8.317 is the build `317-bd2a2` that the LCG_109 view links, and `pythia_env.sh` pins its
  hash for the same reason. The Pythia runs of `MIX26` were generated with it, and so was the
  Pythia example file of `examples/data` on 2026-12-08.

Both scripts were then run end to end in the container, as they stood then; each wrote its particle file and its shape file and removed the HepMC. The shape code has
changed since in two ways: it leaves out the photons radiated by the beams (above), and it takes
the HepMC format from the listing line of the file, so it also reads the HepMC2 files that Herwig
7.3 writes through HepMC3 without `--fmt`. The particle files it writes have not changed.

## The thrust axis, and why two versions of it ship

`compute_efps.py` computes the event shapes with an exact thrust axis: for each pair of
momenta the axis perpendicular to both fixes the hemisphere of every other particle, the four
sign choices for the pair complete the candidate, and the largest candidate is the thrust. The
single-seed sign iteration it replaced on 2026-09-28 converges to a local maximum in a few
percent of Z-pole events, which puts those events into the far tail of one minus thrust and moves
its mean up. The samples of `E`, `F`, `MIX17` and `MIX26` were generated after the change, so their
closure tables use the exact axis.

`gentune/features.py` keeps the old finder on purpose. It only sets the frame the per-particle
features are expressed in, and `extract_particles_full_flavor.py` built the training samples of
every released network in that frame, those of the paper included. A user's events must be
embedded in the same frame. The two are separated so that the observable is right and the
embedding is consistent.

An event shape computed from the features, as `gentune.bands.observables` does for the example
scripts, sits on the old axis and sees at most the 100 hardest particles. On the 1,149,840 events
of the reference sample of `MIX17`, without the beam photons, its mean of 1 - T lies 1.05 percent
above the mean on the exact axis that the deposit holds.
