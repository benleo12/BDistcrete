# Continuous generator-parameter reweighting

This is the released code and trained networks of *Beyond Discrete Variations: Factorized
Reweighting for Event Generator Uncertainties* (Assi and Thaler). It answers one question, per event, without running a
generator:

> I have an event sample from Sherpa, Herwig or Pythia. What weights turn it into the sample I would
> have got with different hadronization and shower parameters?

A trained classifier gives the log-ratio of the two event densities, so the weights are exact
in the limit that the classifier is exact, and the accuracy is measured rather than assumed.
The point is that the parameters move **continuously**. A conventional shower or hadronization
uncertainty is a handful of discrete alternative tunes, and there is no way to interpolate
between them, to put a prior on them, or to condition them on data. Here the parameters are the
argument of a function.

Everything here is numpy. There is no deep learning framework to install and no version of one
to match.

## Start here

Four steps, from nothing to a checked install:

```
git clone https://github.com/benleo12/BDistcrete
cd BDistcrete && python3 -m venv .venv && source .venv/bin/activate
pip install numpy
cd analysis/release && python -m gentune.selftest models
```

numpy is the only dependency (`pyproject.toml`: Python 3.9 or later, numpy 2.0 or later; 2.0 is the
oldest numpy the release was tested with). The clone downloads about 2.3 GB, most of it the paper's
two reference samples (What is here, below), and takes about 4.7 GB on disk.
The self-test takes about 4 seconds on a MacBook Pro with an Apple M3 Max (14 cores, 36 GB) and
numpy 2.5.5. Every command below runs from `analysis/release`, and the scripts in `examples/` import
`gentune` from the folder next to them, so nothing else needs installing. If the self-test does not
print PASS for the stage you intend to use, stop.

Four tests check the rest of `gentune` with numpy alone: the mixture of two generators, the bands
and the beam-photon rule on the self-test events, the mixture of three generators and its prior on
the shares, the maximum-entropy shape step, and rate matching with finite-difference response checks
on synthetic events:

```
python tests/test_mixture.py
python tests/test_mixture3.py
python tests/test_maxent.py
python tests/test_rate_matching.py
```

Then weight a sample, here the Herwig example file, from the default tune to a larger diquark
weight:

```
python examples/reweight_own_events.py --stage MIX17 --hepmc examples/data/herwig_default.hepmc.gz \
    --from herwig-default --to herwig-default H:pwtdiquark=0.40 --out weights.npz
```

`weights.npz` holds `weights`, one per event in the order of the file, so `weights[i]` is the
weight of the i-th event of the file, and they sum to one: multiply by the number of events for
weights that average one, as a histogram filled event by event expects. `event_number[i]` is the
number that event carries in the file (Herwig counts from 1, Sherpa from 0). Next to them are both
points, the parameter names, and the per-event observables of `gentune.bands.observables` (Bands,
below), `per_event` with one column per name in `observables`. For `MIX17` and `MIX26` there are
also the weights of each generator whose share of the mixture is not zero, `weights_sherpa`,
`weights_herwig` and, for `MIX26`, `weights_pythia` (Two generators at once, below).

`--from` is the point the sample was generated at and `--to` the point you want. Each is either
one number per parameter, in the order the listing prints, or a preset followed by the
parameters to change, as `name=value`. `sherpa-default`, `herwig-default` and `pythia-default` are
the generators' own defaults, the values a card that sets nothing gets, and `default` is the paper's
central point (below). For `MIX17` a sample made by one generator sits at an edge of the fraction, 0
for Sherpa and 1 for Herwig, for `MIX26` at a corner of the shares (Three generators at once, below),
and `--from` must be such a point. The presets put the other generators' parameters at the centre of
their boxes, where the training runs had them; they do not enter the weights.

With `--list`, or without `--hepmc`, it prints the parameters, their ranges and defaults, and the
defaults as card lines (`python examples/reweight_own_events.py --stage MIX17 --list`). A point
with the wrong number of values, or outside the box, is refused with the name, value and range of
each parameter that is wrong.

To look at what a head does across one parameter, with the 2000 events that ship with it:

```
python examples/parameter_scan.py --stage E --axis alphas
```

## What the self-test checks

`python -m gentune.selftest models` has two stages, and a check of the beam-photon rule between
them.

The first stage runs the trunk and the head over the 2000 reference events that every released stage
ships, and compares with the logits that the shipped files produce for them. The stored events
hold the six per-particle columns already constructed, so this stage exercises the two networks
and the final column mapping but not the HepMC parsing or the thrust frame that produced those
columns. The training run's own logits are stored alongside as `logit_probe_from_export`, with the
largest difference between the two as `precision_gap`, so that gap is on the record rather than
hidden. Each line also prints `dA(vs training)`, the largest difference between the event vectors
the shipped trunk computes from the stored features and those the training run exported. It is
printed for the record; the logits are the test. The lines of `MIX17` and `MIX26` print a small
`N_eff/N` and a note under each: their stored probe pairs move only the shares of the generators,
for `MIX17` the fraction from 0.5 to 0.9 and for `MIX26` from a third each to Pythia alone, through
the network's own interpolation between the generators, so most of the reference events lose their
weight. That is expected and is not a failure. The other stages move one parameter and keep
`N_eff/N` near one.

Between the two stages, the rule that finds the photons radiated by the beams
(`gentune.beam_photons`) runs on the stored events of every stage, and the self-test checks what
the rule states, event by event. The networks read every particle, but the paper leaves these
photons out of every observable (below).

The second stage covers the rest of the path. It reads the three example files in `examples/data/`,
30 Herwig 7.3.0 events in HepMC2, 40 Sherpa 3.0.4 events in HepMC3 and 100 Pythia 8.317 events in
HepMC3, all at the generators' default tunes and made with the training cards. It runs them through
the parsing, the thrust frame, the trunk and the head, the Sherpa and Herwig files through `MIX17`
and all three through `MIX26`, and compares the features and the weights of one parameter pair per
file with `examples/data/expected.npz` and `expected_MIX26.npz`. The comparison allows for the thrust axis, which
comes from an iteration that can end on the other of two nearly tied axes when the last bit of a
dot product differs between machines. So the columns that do not depend on the axis must agree in
every event to 1e-5, at most 5 percent of the events may move their axis, and every other event
must reproduce its log weight to 0.01. `examples/data/README.md` says how the files were made and
where these tolerances come from. If the example files are not there, this stage says which are
missing and is skipped, and the results above it stand.

All four stages were trained on per-particle features stored as float16, and their trunk
files say so (`feature_precision`). `Trunk` rounds your features the same way before the network
sees them, which reproduces the training inputs. Read in float32 instead, the reweighted means of
`MIX17` would move by up to 0.17 percent, against an accuracy floor of 0.15 percent (Accuracy,
below), those of `MIX26` by up to 0.28 percent, and those of `E` and `F` by 0.02 percent
(`analysis/precision_gap.py`, and for `MIX26` `analysis/g3/release/stage_table_g3.py`).

## Installing the package alone

The package also installs with pip, without a checkout:

```
pip install 'git+https://github.com/benleo12/BDistcrete#subdirectory=analysis/release'
```

This installs `gentune` and numpy and nothing else. The networks in `models/`, the example files
in `examples/data/` and the scripts in `examples/` are not part of the package, so they still come
from a checkout, and the installed package is pointed at them by path, here from the top of the
checkout:

```
python -m gentune.selftest analysis/release/models analysis/release/examples/data
```

Without the second argument the second stage of the self-test is skipped, because by default it
looks for the example files next to the installed package, where they are not. From a checkout,
`pip install analysis/release` at the top of it installs `gentune` from there.

## The two things you can ask for, which are not the same

```python
from gentune import Head, Trunk, features

head  = Head('models/E_head.npz')
trunk = Trunk('models/E_trunk.npz')

F, M, _ = features.features_from_events(features.parse_hepmc('examples/data/sherpa_default.hepmc.gz'))
A = trunk.embed(features.trunk_features(F), M)

theta_from = [0.118, 0.68, 3.9, 0.48, 0.46, 0.17, 0.97, 0.18]   # where the sample was made
theta_to   = [0.120, 0.68, 3.9, 0.48, 0.46, 0.17, 0.97, 0.18]
w = head.ratio_weights(A, theta_to, theta_from)   # your sample, generated at theta_from
print(head.n_eff(w))
```

`ratio_weights` is almost always the one you want. The classifier learned the log-ratio of each
parameter point to a common reference, which is the pooled union of all the training runs. The
difference of two of those logits is the log-ratio between the two points with the reference
cancelled exactly, so it applies to a sample generated at either point and needs no reference
events at all. Pass the parameters your sample was actually generated at as `theta_from`.

`head.weights(A, theta)` reweights the reference sample itself. It is correct only on reference
events, which means the events shipped with the export or events you generated from the same
pooled configuration. Using it on a sample from a single parameter point is a mistake that
produces plausible looking and wrong numbers. The 2000 events of every
`models/<stage>_selftest.npz` are reference events, drawn from that stage's reference sample, and
`reference_index` gives the place of each one in it, so `weights` is correct on them. Their event
vectors are stored as `AE`.

Both return weights normalized to sum to one over the events you passed in, in the order you
passed them: `w[i]` belongs to the event of row `i` of `A`. `parse_hepmc` returns the events in
the order of the file, with the event number of each in `.numbers`, so for a HepMC file `w[i]` is
the weight of its i-th event, numbered `events.numbers[i]` there. Use `head.n_eff(w)` to see how
many events are effectively carrying the result. When that falls well below the event count the
weights are still correct, and the errors on anything computed from them grow accordingly.

## Two generators at once: MIX17

`MIX17` holds Sherpa and Herwig in one network, so that "which generator" stops being a discrete
choice you cannot interpolate and becomes a number you can put a prior on: the fraction xi of
Herwig. A point is the two generators' parameters followed by the fraction,
`theta = (*theta_S, *theta_H, xi)`, with xi in [0, 1]. The paper's prediction at that point mixes
the predictions of the two generators,

    <O>(theta)  =  (1 - xi) <O>_S(theta_S)  +  xi <O>_H(theta_H) ,

as if each event came from Sherpa with probability 1 - xi and from Herwig with probability xi.
Each generator's prediction comes from its own weights on the same events: the head at xi = 0 is
the log ratio of Sherpa at theta_S, and at xi = 1 that of Herwig at theta_H, and each set of
weights sums to one. `gentune.mixture` does this:

```python
import numpy as np
from gentune import load_head, axes, bands, mixture

head = load_head('models/MIX17_head.npz')           # the right class for any export
sb = np.load('models/MIX17_selftest.npz')          # 2000 reference events of MIX17
A = head.pack(sb['AE'], np.float64)                # their event vectors, converted once
obs = bands.observables(sb['particles'], sb['mask'].astype(bool))
theta = axes.default('MIX17')                      # both default tunes, xi = 1/2
w = mixture.weights(head, A, theta)                # {'sherpa': w_S, 'herwig': w_H}
print(mixture.mean_and_error(w, obs['n_ch'], theta), mixture.n_eff(w))
```

`mixture.mean(w, O, theta)` gives the mixed mean of any per-event array `O`, and
`mixture.histogram` the mixed distribution, each bin the fraction of all events in it over its
width. A mean over part of the events, such as the mean of 1 - T inside the window of a
calculation, is each generator's own mean there, mixed with the same (1 - xi, xi):
`mixture.mean(w, O, theta, mask=...)`. A calculation is imposed on each generator alone and the
two imposed predictions are then mixed (`mixture.impose`, [`IMPOSE.md`](IMPOSE.md)).
`mixture.event_weights(w, theta)` gives one weight per event, (1 - xi) w_S + xi w_H, for a
histogram filled event by event; its mean over all events is the mixed mean, its mean over part of
the events is not. A generator whose coefficient is zero, Herwig at xi = 0 or Sherpa at xi = 1, is
left out.

For a sample of your own, made by one generator, pass the point it was made at as `theta_from`,
with the fraction 0 for Sherpa or 1 for Herwig: `mixture.weights(head, A, theta, theta_from=src)`
then gives the ratio weights of each generator against your sample, with `A` from `MIX17`'s own
trunk. A head can take the vectors of another stage's trunk with no error, and the weights are
then wrong. On a sample of one generator, the other generator's prediction comes from reweighting
its events across the generators, and in our tests only 1 to 5 percent of the events then stay effective
(`mixture.n_eff(w)` gives the number). Use your own sample for other parameter points of its own
generator, and the combined reference sample for a mixture.

The head at an interior xi has a value of its own. `head.logit(A, theta)` there is the network's
interpolation `(1 - xi) l_S + xi l_H` between the log ratios `l_S` and `l_H` of the two generators,
and `head.weights(A, theta)` the weights of the density q_S^(1 - xi) q_H^xi it stands for. The
network was trained on runs at xi = 0 and 1 only, and the paper does not use it in between, so
`weights` and `ratio_weights` warn there (`GeometricFractionWarning`). The edges are exact rather
than approximate: at xi = 0 the head is `l_S` itself and its derivative with respect to `theta_H`
vanishes identically, and the same holds at xi = 1 for `theta_S`. `split()` divides a parameter
vector into its three pieces, and the block sizes `head.nS` and `head.nH` are read from the
exported networks rather than assumed.

A mixture head inherits the accuracy of both sides, so the weaker of the two sets the floor, and
`STAGES.md` reports it measured rather than inferred.

## The learning band of MIX17

The paper's learning band comes from the WiFi fit of Benevedes and Thaler (arXiv:2506.00113).
For one generator at its own fraction, its basis functions are the cross terms of the M = 4
members, the event vector of member `i` against the parameter vector of member `j`, plus a
constant,

    log r(Phi, theta) = w_0 + sum_ij w_ij < a_i(Phi), b_j(theta) > ,

with `b_j` the parameter network of Sherpa at xi = 0 and that of Herwig at xi = 1.
`models/MIX17_wifi.npz` holds the fitted coefficients `w` (`w_0` first, then `w_ij` row by row) and
their covariance `C`. The prediction uses the mean of the members in the same basis, `w_ij` equal
to 1/(M T) on the diagonal and zero elsewhere, with T the head's calibration constant. The learning
band of one generator's weighted mean `<O>_g` is `sqrt(g C g)`, where `g`, the derivative of the
mean with respect to `w`, is the weighted covariance of `O` with the basis functions. The mixed
prediction has the derivative `(1 - xi) g_S + xi g_H`, and as in the paper its square is averaged
over xi flat on [0, 1],

    band^2 = ( g_S C g_S + g_H C g_H + g_S C g_H ) / 3 ,

so both generators enter whatever the xi of the point. With a calculation imposed, the derivative
also runs through the multipliers solved again. `analysis/wifi_fit.py` makes the fit and
`analysis/three_bands.py` propagates it.

```python
wifi = 'models/MIX17_wifi.npz'
print(mixture.learning_band(head, A, theta, obs['n_ch'], wifi))   # the mixture, xi flat on [0, 1]
th_S = mixture.at_fraction(theta, 0.0)                               # Sherpa alone at theta_S
B = head.wifi_basis(A, th_S)                                         # (events, 1 + M^2)
print(head.learning_band(A, th_S, obs['n_ch'], wifi))                # sqrt(g C g) of Sherpa alone
```

Column 0 of the basis is the constant and column `k = 1 + i*M + j` is `< a_i(Phi), b_j(theta) >`,
with `i` the member of the event vector and `j` the member of the parameter vector, both counted
from zero. That is the order of `w`. `O` may be one value per event or one column per observable.
`mask` restricts each generator's mean to a subset of the events, normalized over it, which gives
the band of a mean inside a window. `theta_from` takes the ratio weights of a sample of your own,
and `counts` multiplies the weights event by event, which with `gentune.bands.resample_counts` is
a bootstrap. `xi_prior=None` takes the band at the xi of the point instead of averaging over it.
With `imposed=(inwin, F, info)` of `mixture.impose` it is the band with the calculation imposed;
without it, the band of the generators alone.

## Three generators at once: MIX26

`MIX26` adds Pythia 8.3 to the two generators of `MIX17`, and is the network of the paper's last
chapter. A point is the three generators' parameters followed by two shares,
`theta = (*theta_S, *theta_H, *theta_P, x_H, x_P)`, and the prediction mixes the three,

    <O>(theta)  =  (1 - x_H - x_P) <O>_S(theta_S)  +  x_H <O>_H(theta_H)  +  x_P <O>_P(theta_P) .

Each generator alone is a corner of the shares: (x_H, x_P) = (0, 0) is Sherpa, (1, 0) Herwig and
(0, 1) Pythia. As for `MIX17`, each generator's weights come from the head at its own corner, each
sums to one, and the paper evaluates the head nowhere else. The Sherpa and Herwig blocks have the
boxes of `E` and `F`, and the Pythia block varies the shower coupling and cutoff and six string
parameters around the Monash 2013 tune (`STAGES.md`). The same calls work, with `'pythia'` added
to every dictionary:

```python
head = load_head('models/MIX26_head.npz')
sb = np.load('models/MIX26_selftest.npz')
A = head.pack(sb['AE'], np.float64)
obs = bands.observables(sb['particles'], sb['mask'].astype(bool))
theta = axes.default('MIX26')                      # the three default tunes, a third each
w = mixture.weights(head, A, theta)                # {'sherpa': w_S, 'herwig': w_H, 'pythia': w_P}
print(mixture.mean_and_error(w, obs['n_ch'], theta), mixture.shares(theta))
```

`mixture.shares(theta)` gives the three shares and `mixture.corner(theta, g)` the point of
generator `g` alone. A sample of your own made by Pythia is `--from pythia-default` in the example
scripts, or `theta_from` with the shares (0, 1).

Where `MIX17` takes the fraction flat on [0, 1], `MIX26` takes the shares from a Dirichlet
distribution with parameter 2/3 for each generator, so that the shares add up to one and no
generator is favoured. Its total concentration of two is the one at which two generators get back
the flat fraction of `MIX17`. Every average over the shares uses it: the learning band, whose
square is `sum_gh E[x_g x_h] g_g C g_h` with `E[x_g x_g] = 5/27` and `E[x_g x_h] = 2/27`
(`mixture.share_moments`); the theory band, `bands.theory_band_mix(dS, dH, dP=dP)`, averaged over
the shares on the grid of the paper's code; and the generator band, whose 2000 points draw the
shares from the same distribution (`bands.lhs_nodes`). The parameters are uniform over the trained
box, except Herwig's shower coupling, whose prior ends at 0.119 (`bands.PRIOR_MIX26`), just above
0.1186, the largest value tuned to LEP data for the recoil scheme of the training runs
(arXiv:1904.11866). The network holds over the whole box, up to 0.130, and
`bands.lhs_nodes(head, prior={})` draws the points over it. The learning band of `MIX26` reads
`models/MIX26_wifi.npz`, its own WiFi fit, in the call above with that file in place of
`MIX17_wifi.npz`.

## Bands

The generator band and the learning band of the paper come from two scripts. On the paper's
reference samples, joined from their parts in `deposit/` (below), they give the paper's bands, on
its observables and in its thrust bins, of the generators alone, and with `--targets` with the
paper's calculation imposed: `reference_MIX26.npz` with `--stage MIX26` for its application with
three generators, `reference_MIX17.npz` with `--stage MIX17` for Sherpa and Herwig alone. They are
bands at the hadron level of these samples, without the factors of a measurement (Comparing with a
measurement, below), so they are not compared with data as they are:

```
python examples/generator_band.py --stage MIX26 --reference-file reference_MIX26.npz --bins paper --targets targets_thrust_rate_shape.npz
python examples/learning_band.py  --stage MIX26 --reference-file reference_MIX26.npz --bins paper --targets targets_thrust_rate_shape.npz
python examples/generator_band.py --stage MIX17 --reference-file reference_MIX17.npz --bins paper
python examples/generator_band.py --stage MIX17 --reference-file reference_MIX17.npz --bins paper --targets targets_thrust_rate_shape.npz
python examples/learning_band.py  --stage MIX17 --reference-file reference_MIX17.npz --bins paper
python examples/learning_band.py  --stage MIX17 --reference-file reference_MIX17.npz --bins paper --targets targets_thrust_rate_shape.npz
```

Runtime grows with the reference size and number of parameter points. The timings below
for the small self-test samples concern generator-only weights. On the
2000 reference events that ship with the networks, without the full sample, the generator band
takes 1.7 seconds and the learning band 0.14 seconds, with statistical errors 24 times larger:

```
python examples/generator_band.py --stage MIX17 --reference
python examples/learning_band.py  --stage MIX17 --reference
```

`generator_band.py` reweights the events to the 2000 points of the paper's generator band, a
Latin hypercube over the whole box with seed 11 (for `MIX26` with Herwig's shower coupling up to
0.119), the fraction of `MIX17` uniform on [0, 1] and the
shares of `MIX26` from the paper's prior. They are built as `analysis/three_bands.py` builds them
and are the paper's points to the last digit, and for `MIX26` to 1e-15 in the shares
(`gentune.bands.lhs_nodes`). For a mixture the prediction at every point is the mixture above, and
with `--targets` the calculation is imposed on each generator alone at every point before the
mixing. For every observable it prints the mean over the points and the band, which is the
standard deviation of the prediction over the points, with its 16th and 84th percentiles, and with
`--targets` the band before the calculation next to it. Next to them are the statistics that limit
the band. `stat. error` is the median over the points of the statistical error of the prediction
at one point (with `--targets` taken at every tenth point, which is enough for a median).
`--bootstrap N` resamples the events N times with replacement and reweights every resample to
every point, which gives `boot sd`, the bootstrap standard deviation of the prediction at a point
(the median over the points), and `boot sd of band`, that of the band itself. It runs by default,
with 100 resamples, for `--reference` and `--hepmc`, is off by default for `--reference-file`, and
is never taken with `--targets`, which would have to impose the calculation again on every
resample. A band whose statistical error at a point is as large as the band, or whose bootstrap
standard deviation is more than a third of it, is marked `*` and named in a warning as not
significant, and a second warning says when the median `N_eff` over the points is below 1000. It
also prints the median, 5th percentile and smallest `N_eff/N` over the points, for each
generator, and how many of the points lie where the training design reached (`head.support()`).
`--nodes` and `--seed` change the hypercube.

`learning_band.py` evaluates the learning band at one point, `--at`, by default the paper's
central point, averaged over the paper's prior on the shares, xi flat on [0, 1] for `MIX17` and the
Dirichlet distribution for `MIX26` (`--xi point` takes it at the shares of `--at`).
`--at` is one number per parameter, or a preset followed by `name=value` changes, as `--to` of
`reweight_own_events.py`, for example `--at default H:pwtdiquark=0.40`. For each observable it
prints the value at the point, the learning band and the statistical error, and with
`--bootstrap N` (not with `--targets`) the bootstrap standard deviation of the band. The WiFi
coefficients ship for `MIX17` and `MIX26`, so this script runs on those two.

**Where the events come from.** `--reference-file FILE` takes the paper's reference sample and
reweights it with the weights of the reference, which are exact there. `--reference` takes the
2000 reference events of `models/<stage>_selftest.npz` in the same way. For `MIX17` they are drawn
from the reference sample of 1,149,840 events, so every statistical error from them is about
`sqrt(1149840/2000)`, 24 times, that of the paper, and for `MIX26` from 1,724,760 events, 29 times. They check the machinery; a band to quote needs
the full reference sample. A bin of a distribution holds about a hundred of the 2000 events, so the
band of a bin from them is mostly statistical noise. `--hepmc FILE --from POINT` takes a sample of your own
and reweights it with ratio weights, `POINT` written as for `--at`. On a sample of your own the
learning band is that of the log ratio between `--from` and `--at`, so for one generator it
vanishes when the two are the same point. The paper quotes the bands only on the reference sample.

**Which stage.** `--stage F` (Herwig) or `--stage E` (Sherpa) gives the band of one generator's
own parameters, the band within that generator. `--stage MIX17` gives the band of the paper's two
generators, which also sweeps the fraction from 0 to 1 and so includes the choice between Sherpa
and Herwig, and `--stage MIX26` that of its three, which sweeps the shares. On a sample of one
generator it does that by reweighting the events toward the other generators, which costs
effective sample size, as `N_eff/N` of each generator shows. For a Herwig sample at its
default tune the two are

```
python examples/generator_band.py --stage F     --hepmc examples/data/herwig_default.hepmc.gz --from herwig-default
python examples/generator_band.py --stage MIX17 --hepmc examples/data/herwig_default.hepmc.gz --from herwig-default
```

and for a Sherpa sample `--stage E` and `--from sherpa-default`, with
`examples/data/sherpa_default.hepmc.gz`. A Pythia sample has no stage of its own: `--stage MIX26`
and `--from pythia-default`, with `examples/data/pythia_default.hepmc.gz`. Your own file goes in
place of the example file.

**The observables.** With `--reference-file` they are the paper's own, read from the file: `1-T`
on the exact thrust axis, `B_T`, `rho_H`, `n_ch` (among the 100 hardest particles, as in the
paper), `n` and `n_baryon` (the whole event). With `--reference` and `--hepmc` they are built from
the per-particle features by `gentune.bands.observables`: `1-T`, `n_ch`, `n` and `n_baryon`, each
over the at most 100 particles the features keep. Both leave out the photons radiated by the
beams, as the paper does in every observable (below). `1-T` from the features is read off the
iterative thrust axis the features are built on, which puts its mean above that of the exact axis
(`generators/README.md`). These names are the values `--hist` takes, `B_T` and `rho_H` with
`--reference-file` only.

**The bins.** `--bins EDGE ...` gives the band of every bin of the distribution of `--hist`, `1-T`
by default. `--bins paper` gives the paper's: DELPHI's thrust distribution at 91.2 GeV from
charged and neutral particles (Rivet `DELPHI_1996_S3430090`, `d11-x01-y02`), all twenty of its
bins, with the edges

    0 0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.10 0.12 0.14 0.16 0.18 0.20 0.25 0.30 0.35 0.40 0.50

kept as the paper's code reads them, rounding included (`gentune.bands.PAPER_THRUST_BINS`), so
every event falls in the paper's bin. Giving these twenty-one numbers to `--bins` gives the same
bins up to that rounding. Each bin is the fraction of all events in it over its width, as in the
paper, which normalizes no distribution over a range of bins. The paper compares with the
measurement as published, which integrates to 0.990 over these bins.

**What `--out` holds.** Both scripts write an npz with the per-event observables (`per_event`,
one column per name in `observables`) and the event numbers (`event_number`: the number on the
event's line in the HepMC file, or for reference events the index in the reference sample), next
to the points, the predictions and their errors, `N_eff`, the histograms and the bootstrap;
`generator_band.py --targets` adds the predictions before the calculation (`means_before`,
`hists_before`).
`generator_band.py --save-weights` adds the weights at every point, one row per point, each row in
the order of the events and summing to one; for `MIX17` they are (1 - xi) w_S + xi w_H (for `MIX26` the
sum over the generators of share times weights), so the band
of the mean of any other per-event quantity `x` of the same events is
`(weights @ x).std(ddof=1)`. The pieces are in `gentune.bands` and `gentune.mixture` for scripts of
your own, which need not import anything from `examples/`: `lhs_nodes`, `observables`,
`reference_observables`, `mean_and_error`, `bin_index`, `histogram`, `resample_counts`,
`resampled_sums`, `theory_band`, `theory_band_mix` and `PAPER_THRUST_BINS` in `bands`, and
`weights`, `mean`, `mean_and_error`, `histogram`, `impose`, `learning_band`, `event_weights` and
`n_eff` in `mixture`.

The paper's central point is every generator at its own defaults with equal shares,
`gentune.axes.default('MIX26')`, and for `MIX17` both at their defaults with a fraction of one half,
`gentune.axes.default('MIX17')` and the `CENTRAL` of `analysis/symmetry/three_bands.sbatch`:

| block | parameters, in the order of the head |
|---|---|
| Sherpa 3.0.4 | `alphas` 0.118, `pt_max` 0.68, `alpha_l` 3.9, `gamma_l` 0.48, `strange_fraction` 0.46, `baryon_fraction` 0.17, `alpha_g` 0.97, `beta_l` 0.18 |
| Herwig 7.3.0 | `alpha_fsr` 0.102337, `ptmin` 0.654714, `clmax` 3.528693, `clpow` 1.849375, `psplit` 0.914156, `pwtsquark` 0.374094, `pwtdiquark` 0.33107, `clsmr` 0.78 |
| Pythia 8.317 (`MIX26`) | `alphas_fsr` 0.1365, `ptmin` 0.5, `alund` 0.68, `blund` 0.98, `sigma_pt` 0.335, `prob_s_ud` 0.217, `prob_qq_q` 0.081, `meson_ud_vector` 0.5 |
| shares | `MIX26`: x_H = x_P = 1/3; `MIX17`: xi = 0.5 |

**Against the paper.** [`examples/reproduce_paper.py`](examples/reproduce_paper.py) runs all of
this on the deposited files, the central predictions before and after the calculation with
their statistical errors, learning bands and theory band, and the generator band over the 2000
points before and after, and compares every number with the paper's (`examples/paper_numbers_MIX26.json`
for the paper's three generators and `examples/paper_numbers.json` for the earlier mixture of two, generated from the rate-and-shape
outputs of the paper's code):

```
python examples/reproduce_paper.py --reference reference_MIX26.npz --targets targets_thrust_rate_shape.npz
python examples/reproduce_paper.py --stage MIX17 --reference reference_MIX17.npz --targets targets_thrust_rate_shape.npz
```

It prints the largest relative difference of each comparison and PASS or FAIL against `--tol`, 1e-6
by default. `--points 0` checks the central predictions and their learning,
statistical and theory components; the complete generator band requires all 2000
points. On the MacBook named in Start here, `MIX26` takes about a minute with `--points 0` and about
2.6 hours with all 2000 points, with about 6.5 GB of memory in both. The current targets impose conditional moments first, then set the window
fraction to the calculated rate. Every theory variation changes both together.
The old `targets_thrust_nlo.npz` remains available for the archived shape-only
prescription; it does not reproduce the current post-imposition numbers.

**Comparing with a measurement.** A measurement defines its own hadron level. DELPHI, for one,
decays K0S, Lambda and the other hyperons (c*tau between 10 and 300 mm), which these samples keep.
`examples/data/convention_factors_MIX26.json` (all three generators) and `convention_factors.json`
(Sherpa and Herwig) hold the factors that take each generator's prediction
from the hadron level of these samples to that of a measurement, per bin of DELPHI's thrust
distribution and for the means, measured with each generator at its default tune. Each entry has
several ratios, and `meta.application` of each file says which goes with which measurement: DELPHI's
distribution takes `c_over_a`, OPAL's `<1-T>` takes `cnu_over_a` (the same decays, with the
neutrinos counted too), and L3's `<n_ch>` takes none. The files are copies of those the paper's
code reads, which `analysis/conventions/make_factors.py` made, and for Pythia
`analysis/g3/app/make_factors_g3.py`. As in the
paper, each generator's prediction is multiplied by its own factors after the calculation is
imposed and before the mixing (`factors=` of `gentune.mixture`), and `reproduce_paper.py` compares
OPAL's `<1-T>` and DELPHI's distribution with the factors too.

## Imposing your own calculation

[`IMPOSE.md`](IMPOSE.md) describes how to impose a calculation, its moments and their
covariance, on the weights of the `MIX17` and `MIX26` reference samples with `gentune.maxent` and
`gentune.mixture`, in numpy, both for the paper's thrust calculation and for one of your own, how
to read a loaded calculation, and what a changed one has to satisfy. It needs the reference sample
and the paper's calculation, the files below, which [`REFERENCE.md`](REFERENCE.md) describes.

## The photons radiated by the beams

The incoming electron and positron radiate photons along the beam, and the generators write them
into the event record. The paper leaves them out of every observable it computes from the
particles of an event: 1 - T, the broadening, the heavy jet mass, the multiplicity of all
particles and the kaon fraction among them. The networks still read every particle, as they were
trained, so the weights are unchanged. The stored particles do not carry their origin, so a rule
finds these photons from the features alone: a massless neutral particle that lies in the plane of
the thrust axis and the beam, with three refinements for photons on the axis itself and for
flags that disagree (`REFERENCE.md`). `gentune/beam_photons.py` holds the rule with its statement
and its self-test, a copy of the paper's `analysis/beam_photons.py`, and `REFERENCE.md` says how
often it acts and where it can be wrong. For your own observables, use the particles
`M & ~beam_photons.beam_photon_mask(F, M)`; `gentune.bands.observables` does this.
`generators/compute_efps.py` removes the same photons before every event shape it writes.

## Being inside the box is not the same as having been sampled

```python
head.check(theta)          # raises outside the box, warns outside the sampled region
head.support(theta)        # score, threshold, ok, nearest
```

`box` is the range of each parameter. `support` is the question of whether the head ever saw a
point like yours, and the two can come apart. Both eight-parameter designs fill their boxes. Each
design holds the points of the earlier design of its generator and 256 points of a scrambled Sobol
sequence over the whole box. The first Herwig design follows the published retunes, which move the
shower coupling with the shower cutoff and the cluster fission mass with its power, and covers a
six-dimensional locus. The Sobol points fill the rest. `check` still tells you when a point is far
from every training point, which `in_box` alone does not, and `generator_band.py` prints how many
of its points pass `support`. A point outside the box, or with the wrong number of values, raises a
`ValueError` that names the index, the name, the value and the range of each parameter at fault.

## Conventions you have to match

A head gives the weights for samples made the way its training samples were made. Your sample
has to match on the following.

- **The process and the energy.** e+e- -> gamma*/Z -> q qbar at sqrt(s) = 91.2 GeV, the Z pole,
  with the shower and hadronization of the generator. No other energy was trained on.
- **The generators.** Sherpa 3.0.4 and Herwig 7.3.0 (the CVMFS build 7.3.0p1, with ThePEG
  2.3.0), pinned in `generators/cvmfs_env.sh`, and Pythia 8.317, pinned in
  `generators/pythia_env.sh`.
- **The cards.** The ones below, from `generators/gen_stageE.sh`, `generators/gen_stageF.sh` and
  `generators/gen_stageP.sh`, with the parameters at the defaults of each generator. Two settings
  in them are not defaults: Sherpa's `ORDER_ALPHAS: 1` (the default is 2) and Herwig's
  `MaxLifeTime 10*mm` (the default is -1, no cut).
- **The stable hadrons.** Every hadron with `c*tau` above 10 mm is left undecayed, in all three
  generators (below).
- **The units.** Momenta and masses in GeV. `features.parse_hepmc` reads the units line that
  HepMC writes after every event line, `U GEV MM` or `U MEV MM`, and converts a MeV file to GeV,
  which gives the same features as the GeV file bit for bit. A file without a units line is read
  as GeV and then checked: if its charged pions do not come out within a factor of ten of their
  mass, it raises a `ValueError` that says what was assumed. `parse_hepmc(path, units='MEV')`
  then reads it, and so does the file with the units line added. The example scripts take the
  same as `--units GEV` or `--units MEV`.
- **The file format.** `features.parse_hepmc` reads HepMC2 and HepMC3 text files, plain or gzipped,
  and takes the format from the file's own header, so it also reads the HepMC2 files that Herwig 7.3
  writes through HepMC3. A header that does not tell raises a `ValueError`.
  `parse_hepmc(path, fmt='hepmc2')` or `fmt='hepmc3'` then forces it, and the example scripts take
  the same as `--fmt`.
- **Unweighted events.** Every event counts once, as in the training samples, and the event
  weights in the file are ignored. A file whose weights are all equal is unweighted and needs
  nothing. With these cards Herwig and Pythia write a weight of 1 on every event and Sherpa one
  constant weight, so all three are. If the weights differ between events, `parse_hepmc` warns once per file,
  and the weights gentune returns must then be multiplied by the file's own, event by event, and
  renormalized, or the sample unweighted first.

The Sherpa run card, `Sherpa.yaml`, at Sherpa's default tune:

```yaml
EVENT_OUTPUT: HepMC3_GenEvent[events]
BEAMS: [11, -11]
BEAM_ENERGIES: 45.6
ALPHAS(MZ): 0.118
ORDER_ALPHAS: 1
SHOWER_GENERATOR: CSS
FRAGMENTATION: Ahadic
AHADIC:
  PT_MAX: 0.68
  ALPHA_L: 3.9
  GAMMA_L: 0.48
  STRANGE_FRACTION: 0.46
  BARYON_FRACTION: 0.17
  ALPHA_G: 0.97
  BETA_L: 0.18
PROCESSES:
- 11 -11 -> 93 93:
    Order: {QCD: 0, EW: 2}
```

with `EVENTS` and `RANDOM_SEED` added. The Herwig input file at Herwig's default tune:

```
read snippets/EECollider.in
cd /Herwig/MatrixElements
insert SubProcess:MatrixElements 0 MEee2gZ2qq
cd /Herwig/Generators
set EventGenerator:EventHandler:LuminosityFunction:Energy 91.2
set /Herwig/Shower/AlphaQCDFSR:AlphaIn 0.102337
set /Herwig/Shower/PTCutOff:pTmin 0.654714*GeV
set /Herwig/Hadronization/ClusterFissioner:ClMaxLight 3.528693
set /Herwig/Hadronization/ClusterFissioner:ClPowLight 1.849375
set /Herwig/Hadronization/ClusterFissioner:PSplitLight 0.914156
set /Herwig/Hadronization/HadronSelector:PwtSquark 0.374094
set /Herwig/Hadronization/HadronSelector:PwtDIquark 0.33107
set /Herwig/Hadronization/ClusterDecayer:ClSmrLight 0.78
set /Herwig/Decays/DecayHandler:MaxLifeTime 10*mm
set /Herwig/Decays/DecayHandler:LifeTimeOption 0
read snippets/HepMC.in
set /Herwig/Analysis/HepMC:PrintEvent 100000000
set /Herwig/Analysis/HepMC:Filename events.hepmc
saverun r9730 EventGenerator
```

with `Herwig read` on this file and then `Herwig run r9730.run -N <events> --seed <seed>`, as
`generators/gen_stageF.sh` does. The Pythia card, `card.cmnd`, at Pythia's default tune, Monash
2013, which `generators/pythia_ee.py` runs and writes out in HepMC3:

```
Beams:idA = 11
Beams:idB = -11
Beams:eCM = 91.2
WeakSingleBoson:ffbar2gmZ = on
23:onMode = off
23:onIfAny = 1 2 3 4 5
PDF:lepton = on
SpaceShower:QEDshowerByL = off
ParticleDecays:limitTau0 = on
ParticleDecays:tau0Max = 10.
Tune:ee = 7
TimeShower:alphaSvalue = 0.1365
TimeShower:pTmin = 0.5
StringZ:aLund = 0.68
StringZ:bLund = 0.98
StringPT:sigma = 0.335
StringFlav:probStoUD = 0.217
StringFlav:probQQtoQ = 0.081
StringFlav:mesonUDvector = 0.5
```

with `Random:setSeed = on` and `Random:seed` added, as `generators/gen_stageP.sh` does. For
another point, `gentune.axes.card(stage, theta)` writes the parameter lines in the same form, and
the listing of `reweight_own_events.py` prints them for the defaults. `examples/data/README.md`
has the three cards as they made the example files.

**The stable-hadron convention is the trap that will get you.** Sherpa keeps hadrons with
`c*tau` above 10 mm as final state particles. Herwig decays K0S, Lambda, Sigma, Xi and Omega by
default, and so does Pythia. The generators therefore disagree about what a final state particle
is unless you make them agree. Every sample here uses the Sherpa convention, which in a Pythia
card is `ParticleDecays:limitTau0 = on` with `ParticleDecays:tau0Max = 10.` (in mm), and in a
Herwig input file

```
set /Herwig/Decays/DecayHandler:MaxLifeTime 10*mm
set /Herwig/Decays/DecayHandler:LifeTimeOption 0
```

Without the first line the particle content differs and the weights are not the ones the model
was trained to give. The second is Herwig's default and is set only to be explicit.

The model then reads each event in its own thrust frame as a set of particles with six features.
If your events are built differently the weights are for a different question. The whole
construction is in `gentune/features.py`, which is deliberately one short file.

- every final state particle of the whole event except neutrinos, both hemispheres. The photons
  radiated by the beams are among them, as in training; only the observables leave them out
- `z` is the energy fraction of the whole event, `cos_theta` is signed against the thrust axis,
  so the hemisphere is carried by the sign, and `phi` is the azimuth around that axis
- at most 100 particles, keeping the hardest, padded and masked
- the per-particle standardization shipped with the model, never your own sample's statistics,
  because normalizing against your own mean removes exactly the between-run differences the
  model reads

The thrust axis of the features is that of an iteration, which the heads were trained with. It
ends on a local maximum in a few percent of Z-pole events. That changes nothing in the weights,
since the training samples were built the same way, but an event shape computed in this frame
differs from one with the exact axis (`generators/README.md`).

## Generator parameters that do not do what their name suggests

Found by reading the code and by scanning, and worth knowing whatever you use these models for.

- `ClusterFissioner:FissionPwtSquark` is inert unless `Fission` is set to `new`. Varying it in
  the default configuration changes nothing.
- `PartonSplitter:SplitPwtSquark`, default 0.824135, was tuned to 7 TeV proton collision
  minimum bias data and never to electron-positron annihilation. It is not an
  electron-positron parameter and is not varied here. The strange weight that is varied,
  `pwtsquark`, is `HadronSelector:PwtSquark`, the weight of a strange pair when a cluster decays
  to hadrons.
- `ClusterDecayer:ClSmrLight`, default 0.78, has never been fitted by any published Herwig
  tune. The one Bayesian study to float it prefers 0.675. It is varied here with a wide range
  for exactly that reason, and it turns out to be weak.
- In Sherpa's Ahadic the cluster decay weight uses `GAMMA_L/KT_0^2` and nothing else, so
  `GAMMA_L` and `KT_0` are one direction and not two. `KT_0` is held.
- `ALPHA_G` multiplies a weight `z^a + (1-z)^a` which is flat at `a = 1` exactly and not
  approximately, so it looks inert from the code and is not. Measured against a flat line it is
  the strongest single parameter for multiplicity in the Sherpa box.
- Sherpa's factorization scale weights are inert for electron-positron collisions. The
  seven-point columns are bitwise duplicates, so treating them as independent inflates a scale
  band by the square root of two.

## What is here

Four trained stages ship. `STAGES.md` gives each one's box, its training design and its measured
closure, and `gentune.axes` names the parameters, in the order the head stores them. The release
names differ from the paper's stage letters, as the last column says: Stages D and E of the paper
are released as `E` and `F`.

| stage | generator | parameters | what it varies | in the paper |
|---|---|---|---|---|
| `E` | Sherpa 3 | 8 | the shower coupling and seven Ahadic hadronization parameters, among them the strange and the baryon fraction. Trained on 352 runs, closure measured at 24 held-out points | Stage D |
| `F` | Herwig 7.3 | 8 | the shower coupling, the shower cutoff and six cluster hadronization parameters, among them the diquark weight that sets baryon production. Trained on 368 runs, closure measured at 24 held-out points | Stage E |
| `MIX17` | Sherpa and Herwig | 17 | the `E` box, the `F` box, and the mixing fraction, 0 for Sherpa alone and 1 for Herwig alone. Reference sample of 1,149,840 events, closure measured at the 48 held-out points of both generators | an earlier mixture of two generators, no longer in the paper |
| `MIX26` | Sherpa, Herwig and Pythia 8.3 | 26 | the `E` box, the `F` box, a box of the Pythia shower and string parameters, and the shares of Herwig and Pythia. Reference sample of 1,724,760 events, closure measured at the 72 held-out points of the three generators | the mixture |

`E`, `F`, `MIX17` and `MIX26` are the networks of the paper. The networks of the paper's Stages A, B and C
(one, two and three parameters) are not here, and neither are those of an earlier draft, which the
git history keeps.

Parameter names, ranges, defaults, the settings they stand for and the traps just above are
printed by

```
python examples/parameter_scan.py --stage F --axis list
python examples/reweight_own_events.py --stage F
```

and `--axis` takes a name as well as an index. The names are short labels that follow the
generator's own, with `S:`, `H:` and `P:` for the blocks of `MIX17` and `MIX26`. A label is not a setting:
`gentune.axes.SETTING` gives the full setting of each, as the training cards write it,
`gentune.axes.DEFAULT` the value the generator ships with, and `gentune.axes.card(stage, theta)`
the card lines for a point. `gentune.axes.verify` recomputes each box from the design CSV that
trained the stage and refuses to label anything if the two disagree, which is what makes the
names a measurement rather than a memory.

In this folder, a few megabytes per stage:

| file | what it is |
|---|---|
| `models/<stage>_head.npz` | the parameter network, the box, the training design, the calibration |
| `models/<stage>_trunk.npz` | the event-side network, so you can embed your own events |
| `models/<stage>_selftest.npz` | 2000 reference events, their place in the reference sample (`reference_index`), and the logits to reproduce |
| `models/MANIFEST.json` | shapes, boxes, checksums, and the verification each stage passed |
| `models/MIX17_wifi.npz`, `models/MIX26_wifi.npz` | the coefficients `w` of the learning band of `MIX17` and `MIX26` and their covariance `C`, described above |
| `gentune/` | the reader, numpy only: `head`, `trunk`, `features`, `axes`, `mixture`, `bands`, `maxent` and `beam_photons`, and the self-test. `pyproject.toml` installs it |
| `examples/` | `reweight_own_events.py`, `parameter_scan.py`, `generator_band.py`, `learning_band.py` and `reproduce_paper.py`, with `paper_numbers_MIX26.json` and `paper_numbers.json`, the paper's numbers it compares with |
| `examples/data/` | the three example HepMC files, what gentune must give for them (`expected.npz`, `expected_MIX26.npz`), and how they were made; `convention_factors_MIX26.json` and `convention_factors.json`, the factors of a comparison with a measurement (Bands, above) |
| `tests/` | `test_mixture.py`, `test_mixture3.py`, `test_maxent.py` and `test_rate_matching.py`, numpy only, and `compare_directlib.py`, which needs torch and the paper's `analysis/directlib.py` |
| `STAGES.md`, `closure_<stage>.csv`, `closure_summary.json`, `accuracy_law.json`, `accuracy_law_points.csv` | the closure of every stage at its held-out points, and the fit of the accuracy law (Accuracy, below) |
| `IMPOSE.md`, `REFERENCE.md` | imposing a calculation in numpy, and the reference samples of `MIX17` and `MIX26` with the paper's calculation |
| `head_direction_response.py` | a check of each head: does it respond more along the parameter directions its training design explored least? Its docstring says how to read the answer. `whitened=0` in its output means that the training fed the parameters to the network without rescaling them by the spread of the design, an option that no released head uses |
| `tools_build_reference.py`, `tools_build_reference_g3.py`, `tools_build_targets.py` | the scripts that built the reference samples of `MIX17` and `MIX26` and the legacy conditional targets (`REFERENCE.md`). `python tools_build_targets.py SRC OUT` rebuilds the targets file from a calculation, for example `SRC` = `../output/thrust_targets_nlo_point.npz` in a full checkout |
| `../rate_matching_targets.py` | reconstructs paired theory rates and writes the current rate-and-shape targets (`REFERENCE.md`) |
| `generators/` | the generator scripts and parameter designs that produced the training samples of the three generators |

The full reference sample, which is what the weights of the reference act on and what the paper's
own figures use, is hundreds of megabytes to a few gigabytes per stage. Those of `MIX26`, 1.41 GB,
and `MIX17`, 865 MB, and the targets files of the thrust calculation are in `deposit/` at the top
of the repository, with `build_reference_MIX26.json` and `build_reference.json`, the records of the
builds of the reference samples, and `SHA256SUMS`, their sha256 checksums. GitHub refuses files over
100 MB, so the reference samples are stored there in parts, 30 and 19. `REFERENCE.md` says what the
files hold and how they were built and checked. From `analysis/release`, join the parts, copy the
targets files and check them:

```
cat ../../deposit/reference_MIX26.npz.part-* > reference_MIX26.npz
cat ../../deposit/reference_MIX17.npz.part-* > reference_MIX17.npz
cp ../../deposit/targets_thrust_*.npz .
grep -v build_reference ../../deposit/SHA256SUMS | shasum -a 256 -c
```

`shasum` must print OK for every listed file (on Linux, write `sha256sum -c` in place of
`shasum -a 256 -c`). `SHA256SUMS` also lists the two build records, which stay in `deposit/`, so
`grep -v` leaves their lines out. To join one sample only, check its line alone, for example
`grep reference_MIX26.npz ../../deposit/SHA256SUMS | shasum -a 256 -c`. The files are then in
`analysis/release`, where the commands above look for them, and git ignores them. The joined files
take another 1.41 GB and 865 MB of disk. If a line says FAILED, do not use that file: run the lines
again, and if it fails again, clone the repository again.

The reference samples of the other stages are available on request. You do not need one to
reweight your own events, which is what `embed` and `logit` are for.

`generators/` is not needed to use a head either. It is there so the samples can be rebuilt and
so the parameter point behind any run id is on the record. `generators/README.md` has the
container recipe, both generators were run from it end to end, and the Herwig build it pins was
checked to give byte-identical events to the one the released sample was generated with.

## Accuracy

`STAGES.md` carries the closure of every released head against the generator on parameter points
held out of training, `closure_<stage>.csv` has it point by point, and `accuracy_law.json` has the
fit described below in machine-readable form, for `E`, `F` and `MIX17`. Every held-out run of these
three has 400,000 events. The closure of `MIX26` is in `STAGES.md` and `closure_MIX26.csv`, at the
72 held-out points of its three generators, each with 320,000 events that took no part in training
or choosing the network; its worst relative shift is 3.4 percent, on the baryon rate at a Herwig
point with an effective sample fraction of 0.12. The six
observables leave out the photons radiated by the beams, as everywhere in the paper. The 48
held-out points of `MIX17` are the 24 of each generator, at the fraction 0 or 1, where the head is
one generator alone, so its closure does not depend on how the predictions are mixed. The paper's
closure widths of these models are in its Table 2, as the mean and standard deviation over three
ensembles.

A single worst-case percentage is a bad way to state this, because it is set by one point and
says nothing about where in the box that point sat. What the data supports is a floor plus a
weak dependence on how far you are asking the weights to move, measured as the displacement
between the target mean and the pooled reference mean in units of the statistical error on
that mean.

    relative error  =  floor  +  slope x displacement

| stage | floor | slope per 100 sigma | scatter | measurements | points above the fit |
|---|---|---|---|---|---|
| E, Sherpa, 8 parameters | 0.14% | -0.08% | 0.08% | 96 | 6 |
| F, Herwig, 8 parameters | 0.11% | 0.06% | 0.11% | 96 | 7 |
| MIX17, the two-generator mixture, 17 parameters | 0.15% | 0.03% | 0.13% | 192 | 14 |

Fitted robustly over four observables at the held points of each stage, with soft down-weighting
rather than rejection, so the points above the fit, more than three scatter units above it, are
identified by the fit rather than by choosing them. The displacements run up to 123 sigma for
Sherpa, 389 for Herwig and 384 for the mixture. The 384 measurements behind the three fits ship as
`accuracy_law_points.csv`, so the fit can be checked rather than taken on trust.

**The four observables are one minus thrust, total multiplicity, total broadening and the heavy
jet mass. The fit does not cover the two flavour rates, the baryon rate and the strange
fraction.** The baryon rate reaches 1.09 percent on `E`, 2.05 on `F` and 1.15 on `MIX17`, with a
standard deviation over the held points of 0.43, 0.70 and 0.48 percent. The strange fraction stays
within 0.6 percent on every stage. So a flavour rate has to be read off `STAGES.md` and
`closure_<stage>.csv` directly rather than predicted from the floor and the slope.

The points above the fit are named in `accuracy_law.json`. On every stage the largest is on one
minus thrust. On `F` it is the Herwig held point 8215, which closes to 1.11 percent where the fit
predicts 0.16. On `MIX17` it is the same point, at 1.20 percent against 0.18, and on `E` the Sherpa
held point 7212, at 0.67 percent against 0.13. These are the points the fit puts more than three
scatter units above the law.

Three things to keep in mind when you use these numbers.

**How hard you push.** On every stage the slope moves the error by at most 0.10 percent over 100
sigma of displacement. Compare it with the floor and the scatter of the stage before you reweight
far from the reference.

**A tenth of a percent is not small on a large sample.** At the held points a pull of one is 0.15
percent on one minus thrust, 0.05 percent on the total multiplicity and 0.17 percent on the baryon
rate, and the worst pulls in `STAGES.md` reach 7.8 on `E` (the baryon rate) and 13.7 on `F` (the
total multiplicity). The model error, not the event count, is what limits these weights there, and
generating more events does not reduce it.

**Seventeen parameters against eight.** The mixture's floor is 0.15 percent, against 0.14 and 0.11
for the two generators alone.

### The calibration constant

Every head carries one scalar, the calibration constant T (a temperature) that divides the logit
before it is exponentiated. All four ship at T = 1.000. Each is the value the training's own
procedure picks: the closure width on one half of the events of every held-out run, brought as close
to one as a fixed grid of T allows, here on the observables without the photons radiated by the
beams. `models/MANIFEST.json` and each head file record it.

## Citation

If you use these models, please cite the paper. `CITATION.bib` has the entry.
