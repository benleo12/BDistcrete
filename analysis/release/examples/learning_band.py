#!/usr/bin/env python3
r"""The learning band of an observable at one point: how well the network knows the log ratio.

    python examples/learning_band.py --stage MIX17 --reference
    python examples/learning_band.py --stage MIX17 --reference-file reference_MIX17.npz --bins paper
    python examples/learning_band.py --stage MIX17 --reference-file reference_MIX17.npz \
        --targets targets_thrust_nlo.npz
    python examples/learning_band.py --stage MIX17 --hepmc examples/data/herwig_default.hepmc.gz \
        --from herwig-default --at herwig-default H:pwtdiquark=0.40 --xi point

The last command reads the Herwig example file; your own file goes in its place. Its point is
Herwig alone (xi = 1), and --xi point takes the band there. Without it the band is averaged over
xi, as in the paper, and Sherpa enters too, at the Sherpa parameters of --at.

This is the learning band of the paper, from the WiFi fit of the ensemble (Benevedes and Thaler,
arXiv:2506.00113). For one generator, head.learning_band() gives sqrt(g^T C g), with C the
covariance of the fitted coefficients in models/MIX17_wifi.npz and g the derivative of the
weighted mean with respect to them, the weighted covariance of the observable with the basis
functions of head.wifi_basis(). For MIX17 the prediction is the paper's mixture,
(1 - xi) <O>_S + xi <O>_H, and its band is that of gentune.mixture.learning_band(): as in the
paper, its square is averaged over xi flat on [0, 1], so both generators enter whatever the xi of
--at. --xi point takes it at the xi of --at instead.

--targets FILE imposes a calculation on each generator alone at --at, as the paper does, and gives
the band of the prediction with it: the derivative then runs through the multipliers solved again.
It needs --reference-file, whose 1 - T is the paper's. Without it, the band of the generators
alone.

These predictions and bands do not carry the factors that take a prediction to the way a
measurement counts its particles, so they are not compared with data as they are.
examples/reproduce_paper.py gives <1-T> and DELPHI's distribution with those factors, with all
their bands.

--at is the point: one number per parameter, or default, sherpa-default or herwig-default
followed by name=value changes, as --to of reweight_own_events.py. By default it is the paper's
central point, both generators at their own defaults and xi = 1/2. The events come from
--reference-file, --reference or --hepmc and --from, as in generator_band.py. On the paper's
reference sample (--reference-file reference_MIX17.npz) at the default point this gives the
paper's learning band. On a sample of your own the band is that of the log ratio between --from
and --at, so for one generator it vanishes when the two are the same point.

Next to each band, "stat. error" is the statistical error of the prediction, as in the paper
(gentune.mixture.mean_and_error). On the 2000 reference events it is about 24 times the paper's
and larger than the learning band. The band itself is a property of the network and does not
shrink with more events, but its estimate from a sample is noisy: --bootstrap N recomputes it on
N resamples of the events and prints its bootstrap sd ("boot sd of band"), and a band whose
bootstrap sd is more than a third of it is marked as not significant. It is not taken with
--targets.

--bins gives the band of every bin of a distribution, the fraction of all events in the bin over
its width, and --bins paper the paper's twenty DELPHI bins of 1 - T. That is the mean of (in the
bin)/(bin width) over all events. A bin of the 2000 reference events holds about a hundred of
them, and the noise of g adds to g^T C g, so the band of a bin comes out larger than the paper's
there. It needs the full sample.

--out writes an npz with the point, the values, bands and errors, the bootstrap, the per-event
observables (per_event, one column per name in observables) and the event numbers.
"""
import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from gentune import load_head, axes, bands, mixture
from gentune.maxent import load_targets
from generator_band import Formatter, Model, add_sample_args, bins_of, load_sample, point


def band_of(model, at, O, wifi, xi_prior, imposed=None, counts=None):
    """The learning band of the prediction of every column of O at the point at."""
    if model.mix:
        return mixture.learning_band(model.head, model.s['A'], at, O, wifi,
                                     theta_from=model.s['src'], xi_prior=xi_prior, counts=counts,
                                     imposed=imposed)
    return model.head.learning_band(model.s['A'], at, O, wifi, theta_from=model.s['src'],
                                    counts=counts, imposed=imposed)


def main():
    head_line, rest = __doc__.split('\n', 1)
    ap = argparse.ArgumentParser(description=head_line, epilog=rest, formatter_class=Formatter)
    add_sample_args(ap)
    ap.add_argument('--at', nargs='+', metavar='VALUE', default=['default'],
                    help="the point: one number per parameter, or default, sherpa-default or "
                         "herwig-default followed by name=value changes. default is the paper's "
                         "central point")
    ap.add_argument('--xi', choices=['flat', 'point'], default='flat',
                    help='a mixture: average the band over the paper\'s prior on the shares (for '
                         'MIX17 xi flat on [0, 1]), or take it at the shares of --at')
    ap.add_argument('--wifi', help='the WiFi weights, by default models/<stage>_wifi.npz')
    ap.add_argument('--bootstrap', type=int, default=0, metavar='N',
                    help='resamples of the events for the bootstrap sd of the band, 0 for none')
    ap.add_argument('--out', help='npz for the point, the values, bands and errors, the '
                                  'bootstrap, the per-event observables and the event numbers')
    a = ap.parse_args()
    t0 = time.time()

    head = load_head(f'{a.models}/{a.stage}_head.npz')
    wifi = a.wifi or f'{a.models}/{a.stage}_wifi.npz'
    if not os.path.exists(wifi):
        print(f'ERROR: {wifi} does not exist. The WiFi weights ship for MIX17 and MIX26 only.')
        return 2
    try:
        at = point(a, head, a.at, 'at')
        s = load_sample(a, head)
        bins = bins_of(a)
        if bins is not None and a.hist not in s['obs']:
            raise ValueError(f'--hist {a.hist} is not among the observables of these events, '
                             f'{", ".join(s["obs"])}. B_T and rho_H need --reference-file')
    except ValueError as e:
        print(f'ERROR: {e}')
        return 2
    model = Model(head, s)
    xi_prior = 'paper' if a.xi == 'flat' else None
    obs = s['obs']
    O = np.column_stack(list(obs.values()))
    N, k = O.shape
    # with the prior every generator enters, whatever the shares of --at: their weights depend on
    # their own parameters alone, so they are taken at equal shares and mixed at those of --at
    eq = 0.5 if getattr(head, 'G', 2) == 2 else (1/3, 1/3)
    w = model.weights(mixture.at_fraction(at, eq) if model.mix and xi_prior else at)
    neff = {g: head.n_eff(v) for g, v in w.items()}
    imp = None
    if a.targets:
        calc = load_targets(a.targets)
        inwin, F = calc.functions(obs['1-T'])
        w, imp = model.impose(w, inwin, F, calc)
    value, stat = model.mean_and_error(w, O, at, imposed=imp)
    band = band_of(model, at, O, wifi, xi_prior, imp)
    nb = 0
    lo = hi = np.zeros(0)
    hval = hstat = hband = np.zeros(0)
    if bins is not None:
        lo, hi = bins
        width = hi - lo
        nb = len(width)
        b = bands.bin_index(obs[a.hist], lo, hi)
        inb = b >= 0
        H = np.zeros((N, nb))                              # (in the bin)/(bin width), all events
        H[inb, b[inb]] = 1/width[b[inb]]
        hval, hstat = model.histogram(b, w, width, at, imposed=imp)
        hband = band_of(model, at, H, wifi, xi_prior, imp)
    B = max(a.bootstrap, 0)
    if B and imp is not None:
        print('--bootstrap is not taken with --targets: the calculation would have to be imposed '
              'again on every resample')
        B = 0
    boot = np.zeros((B, k + nb))
    if B:
        C = bands.resample_counts(N, B, seed=0)
        for r in range(B):
            boot[r, :k] = band_of(model, at, O, wifi, xi_prior, counts=C[r])
            if nb:
                boot[r, k:] = band_of(model, at, H, wifi, xi_prior, counts=C[r])
        boot_band = boot.std(0, ddof=1)
        weak = boot_band > np.r_[band, hband]/3

    nm = axes.names(a.stage, head.nt)
    print(f'\n{a.stage} at ' + ', '.join(f'{n}={v:g}' for n, v in zip(nm, at)) +
          f' [{time.time() - t0:.0f} s]')
    for g, v in neff.items():
        print(f'N_eff/N{" of " + g if g else ""} = {v/N:.3f} of {N:,} events')
    if model.mix:
        print('the learning band ' + ('averaged over the paper\'s prior on the shares'
                                      if xi_prior else
                                      f'at the shares {" ".join(f"{v:g}" for v in at[head.nt - head.nfrac:])}'))
    what = ', with the calculation imposed on each generator' if imp is not None else \
        ', the generators alone'
    bcol = f' {"boot sd of band":>16}' if B else ''
    print(f'\n{"observable":<10} {"value":>12} {"learning band":>14} {"stat. error":>12}{bcol}'
          f'      ({what[2:]})')
    for j, name in enumerate(obs):
        bv = f' {boot_band[j]:>16.3g}{"  *" if weak[j] else ""}' if B else ''
        print(f'{name:<10} {value[j]:>12.6g} {band[j]:>14.3g} {stat[j]:>12.3g}{bv}')
    if nb:
        print(f'\n{a.hist} distribution, the fraction of all events in each bin over its width')
        print(f'{"from":>8} {"to":>8} {"value":>12} {"learning band":>14} {"stat. error":>12}{bcol}')
        for i in range(nb):
            bv = f' {boot_band[k + i]:>16.3g}{"  *" if weak[k + i] else ""}' if B else ''
            print(f'{lo[i]:>8.4g} {hi[i]:>8.4g} {hval[i]:>12.5g} {hband[i]:>14.3g} '
                  f'{hstat[i]:>12.3g}{bv}')
    print('\nstat. error is the statistical error of the prediction' +
          (', with the calculation imposed' if imp is not None else '') +
          (f', and boot sd of band the bootstrap sd of the learning band from {B} resamples of '
           f'the {N:,} events' if B else ''))
    if B and weak.any():
        labels = np.array(list(obs) + [f'bin {lo[i]:.4g}-{hi[i]:.4g}' for i in range(nb)])
        print(f'WARNING the learning band is not significant for {", ".join(labels[weak])} '
              f'(marked *): its bootstrap sd is more than a third of it. Quoting it needs a larger '
              f'sample' + ('.' if a.reference_file else
                           ', such as the full reference sample (--reference-file).'))
    if a.out:
        np.savez(a.out, theta=at, names=np.array(nm), observables=np.array(list(obs)),
                 value=value, learning=band, stat=stat, n_eff=np.array(list(neff.values())),
                 generators=np.array(list(neff)), xi_prior=a.xi, targets=a.targets or '',
                 n_events=N, event_number=np.asarray(s['event_number']), per_event=O,
                 hist_observable=a.hist if nb else '', lo=lo, hi=hi, hist_value=hval,
                 hist_learning=hband, hist_stat=hstat, bootstrap=B, boot_learning=boot[:, :k],
                 boot_hist_learning=boot[:, k:])
        print(f'wrote {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
