# Guide for Claude Code

This repository holds the code and results of *Beyond Discrete Variations: Factorized Reweighting
for Event Generator Uncertainties* (B. Assi and J. Thaler). The paper's LaTeX source is in the
private repository github.com/benleo12/Reweighting-generator-parameters, which Overleaf pulls
from; the current version is its branch `three-generators`. To check the text against the code,
authors can clone it next to this one with
`git clone -b three-generators https://github.com/benleo12/Reweighting-generator-parameters paper`
and read `paper/main.tex` and its four macro files: `numbers.tex` (`phase2tools/make_numbers.py`),
`numbers_g3.tex` (`phase2tools/make_numbers_g3.py`), `rate_numbers.tex`
(`rate_matching_outputs.py`) and `review_numbers.tex` (typed, with its sources in its comments).
`main.tex` reads `numbers_g3.tex` last, with `\newcommand` turned into `\def`, so a macro of that
file replaces the one of the same name: every `\Rate*`, `\Env*`, `\Mom*`, `\Calc*`, `\LowBin*`
and `\TbNodes` the paper prints is the three-generator value. Section, figure, table and equation
numbers below follow the compiled paper (`main.aux`). Run every command from `analysis/`. A number
quoted below names its macro in parentheses: unmarked from `numbers.tex`, marked g3 from
`numbers_g3.tex`, marked review from `review_numbers.tex`. Numbers typed in `main.tex` are marked
typed.

## What the paper does

Event generators give fully exclusive final states, but their predictions depend on their
parameters and on the choice of generator. The paper builds positive weights that move one stored
reference sample of e+e- → hadrons at the Z pole to any parameter point of any of several
generators, and to any probabilistic mixture of them.

- **Factorized classifier** (Sec. 2.2). The classifier output is an inner product,
  f(Φ, θ) = ⟨a(Φ), b(θ)⟩ (Eq. (2.5)). The event functions a(Φ) are computed once for the reference
  events, so the weights at a new point are one matrix-vector product, and the derivatives of a
  prediction are covariances over the same events (Eq. (2.6)).
- **Mixture of G generators** (Sec. 2.3). q = Σ_g ξ_g q_g(θ_g) with ξ_g ≥ 0 and Σ_g ξ_g = 1
  (Eq. (2.9)). The generators share a(Φ) and each has its own parameter network b_g. Each
  generator's weights are normalized over the reference events before mixing (Eq. (2.11)), so
  every average over all events is exactly linear in the fractions. For two generators,
  q = (1 − ξ) q_S + ξ q_H (Eq. (2.12)).
- **Learning band** (Sec. 2.5). The covariance C of a coefficient fit of the members' products on
  reserved events (the w_i f_i ensembles of Benevedes and Thaler, arXiv:2506.00113), propagated
  around the ensemble average, which stays the prediction.
- **Generator band** (Sec. 4). The standard deviation of a prediction under an explicit prior:
  each parameter uniform over its range, the fractions from a Dirichlet prior with total
  concentration two. The paper samples the prior directly. Linear propagation (Eqs. (4.4) to
  (4.6), (A.8)) is checked against the samples in App. C.1 and used for the learning band.
- **Application** (Sec. 5). Maximum-entropy weights impose fourteen moments of an NNLL+NLO thrust
  calculation in the window 0.05 ≤ τ < 1/3 on each generator, and a second step matches the
  calculated fraction of events in the window. The generator, theory, learning and statistical
  components are combined in quadrature (Eq. (5.8), Table 4). No band needs a new generator run or
  a new pass of the event network.

Sec. 2 builds the method for any G. Sec. 3 tests the weights against independent generator runs
with Sherpa and Herwig alone and in their seventeen-parameter mixture, and compares them with
conventional DCTR. From Sec. 4 on, Pythia is added: Sec. 4 (priors and propagation), Sec. 5 (the
thrust application), Apps. B and C and the conclusions use the twenty-six-parameter mixture of
Sherpa, Herwig and Pythia. App. A gives the samples, final states, observables, network and
training, the expansion of the log density ratio with a Gaussian toy, and the properties of
generator mixtures (the arithmetic mixture, the prior on the fractions). App. B gives the thrust
calculation and the propagation with the rate and shape constraints; App. C the propagation
checks, the checks of rate matching, the details of the thrust comparison and the budget of seven
integrated observables.

**There is no α_s fit in the paper.** α_s(M_Z) = 0.1137 (`\CalcAlphas`, g3) and α_0 = 0.524
(`\CalcAlphaZero`, g3) are fixed inputs of the calculation and are not varied. They are the fit
of Gehrmann, Luisoni and Monni in the log-R scheme (Eur. Phys. J. C 73 (2013) 2265, the table after
Eq. (43)), which `output/calc_point.json` holds. Refitting both to DELPHI between τ = 0.05 and 0.30
with the paper's calculation gives 0.1145 and 0.507 (`\CalcRefitAlphas`, `\CalcRefitAlphaZero`,
g3), quoted as a check only. Their fitted uncertainties are not in the bands. The generator
defaults were tuned to LEP data, so the comparison with DELPHI is not a blind test of the
generators (App. C.3).

**Every number of the paper is at calibration constant 1.** The paper has no calibration constant
κ: the weight is e^f, normalized over the reference events. The training code still fits a
temperature T on the selection events (`fit_temperature`, `T_GRID` in `r2_ladder.py`) and stores
it in the export, but every scoring behind a quoted number sets `LADDER_SCORE_T=1.0`
(`oos/scripts/score_oos.sh`, `resel/rescore/score_resel.sh`, `g3/scripts/train_p.sbatch`), and
the header of the paper's `numbers.tex` states that every number is at calibration constant 1. The
released heads all ship at T = 1.000 (`release/README.md`, The calibration constant).

## The classifier weight and how it relates to DCTR

**Estimator.** A classifier separates events generated at θ from events of a reference sample,
with θ as an input, by minimizing the binary cross entropy (Eq. (2.3)). Its minimizer is the log
density ratio (Eq. (2.4)), and the weight is e^f normalized to sum to one over the reference
events. This is DCTR (Andreassen and Nachman, 2019). The paper uses its classifier with its
training objective unchanged and does not claim a new estimator.

**Factorized network** (`CondPFN` in `r2_ladder.py`, Sec. 3.1, App. A.4). f(Φ, θ) = Σ_k a_k(Φ) b_k(θ).
- a(Φ) is a particle flow network: a per-particle map (100, 100, 256), a sum over particles divided
  by a constant fixed on the first 4096 reference events, and an event map of three hidden layers
  of 100 nodes with K outputs. b(θ) has three hidden layers of 100 nodes with K outputs.
- Every hidden node applies SiLU, x/(1 + e^-x), so the weights and their derivatives in θ are
  smooth. The derivatives are ⟨a(Φ), ∂b/∂θ_p⟩, inner products with the stored a(Φ).
- Inputs (App. A.4): at most the 100 most energetic particles, neutrinos excluded and the ISR
  photons kept, each with cos ϑ, φ, log(E/E_vis) and log sin²ϑ about an iterative thrust axis, plus
  log10 m, the baryon number and a particle-antiparticle tag where hadronization parameters vary.
  The cut to 100 particles affects at most 0.046 percent of events (`\TruncMaxPercent`).
- Every model uses K = 48 and N = 4 members (typed), each trained from its own seed on a bootstrap
  resample of the training runs with a fifth of every run set aside. The two-generator models
  train 324000 Adam steps (`docs/REPRODUCE.md`), with a cosine step size from 10^-3 to 10^-5
  (`eta_min=LR/100` in `r2_ladder.py`); the three-generator mixture trains 648000
  (`docs/REPRODUCE.md`, Three generators) and the wide scan 1.8 × 10^4 (typed).
- Selection (App. A.4): the saved network whose mean closure width on the selection events, 4 × 10^4
  of each original held-out run (typed), is closest to one, with the width divided by B − 1, at
  T = 1 and since December 2026 on the photon-free observables (`analysis/resel`). The paper
  states that selecting with the expected no-difference width instead leaves the mixture's choice
  unchanged (`resel/selection_pf.py`).
- `r2_ladder.py` alone defaults to other settings (K = 24, 36000 steps, ReLU). The batch scripts
  `symmetry/train_p2.sbatch` and `symmetry/train_mixgeo.sbatch` set `LADDER_ENS=4`,
  `LADDER_ACT=silu`, `LADDER_EMB_SCALE=auto`, `LADDER_LR=1e-3`, `LADDER_FIT_FRAC=0.2` and
  `LADDER_BOOTSTRAP=1`. `LADDER_K` and `LADDER_STEPS` come from `K` and `STEPS`.
  `train_p2.sbatch` requires both, and `train_mixgeo.sbatch` defaults to K = 48 and 36000 steps,
  so pass `K=48 STEPS=324000`. `g3/scripts/train_p.sbatch` sets the same recipe for the
  three-generator mixture.

**Mixture heads** (Sec. 2.3, App. A.6). The code's mixture networks are `GeoMixturePFN`
(`LADDER_HEAD_KIND=geometric`, two generators, trained by `stage_mixture.py`) and `Geo3MixturePFN`
(`LADDER_HEAD_KIND=geometric3`, three generators, in the copy `g3/scripts/r2_ladder.py`). They
share a(Φ) and give each generator its own parameter network.
- At an interior fraction the head is the network's geometric interpolation of the log ratios,
  (1 − ξ) ℓ_S + ξ ℓ_H. **The paper does not use it.** It evaluates each head only at its corners,
  where it is exactly one generator's log ratio, normalizes each generator's weights over the
  reference events, and mixes the predictions linearly, as in Eq. (2.11). The scripts take this as
  `MIX=linear` and write outputs ending in `_lin`; `gentune.mixture` does it in the release, and
  `head.weights` warns at an interior fraction (`GeometricFractionWarning`). App. A.6.1 gives the
  reasons for the arithmetic mixture.
- No generator produces an interior fraction, so the mixtures train on pure runs only
  (`LADDER_TARGET_PURE=1`): 352 Sherpa and 368 Herwig runs, 720 in all, and with the 360 Pythia runs
  1080 (App. A.1, typed). `LADDER_MIX_SPLIT` and `LADDER_MIX_SPLIT3` set the parameter blocks.
- θ = (θ_S, θ_H, ξ) for two generators. For three, θ = (θ_S, θ_H, θ_P, x_H, x_P), with fractions
  (1 − x_H − x_P, x_H, x_P) (`Geo3MixturePFN` docstring).
- `MixturePFN` (`LADDER_HEAD_KIND=mixture`) is the additive head log[(1 − ξ)e^{ℓ_S} + ξe^{ℓ_H}] of an
  earlier draft.

**Reference sample** (Sec. 2.4). The reference is the union of all training runs with equal
weight, which bounds the weight by the number of runs M at every training point. Stages A to E
pool 12 000 events of every training run, and the mixtures 1597, 1 149 840 events for two
generators and 1 724 760 for three (App. A.1, typed). Over the wide coupling scan the mean closure
widths are 1.28 for a single central run, 1.13 for the union of all 21 runs and 1.03 for the union
of the 7 runs nearest each target (`\WideSingleMean`, `\WidePoolMean`, `\WideLocalMean`). The single
run gives 2.13 at α_s^sh = 0.083 (`\WideSingleWorst`), where its effective number of events is 182
of 63 000 (`\WideSingleESS`, `\WideRefEvents`, review). With the calculation imposed at the default
tunes, the largest weight is 18, 10 and 3.9 times the mean for Sherpa, Herwig and Pythia alone and
6 for the mixture at equal fractions (`\RateMaxWeight{Sherpa,Herwig,Pythia,Mid}`, g3, App. C.2).

**The DCTR network** (`cat` in the code) is trained through `symmetry/train_p2.sbatch` with `cat` as
the network in `SPECS` (`STAGE:NET:SEED`), by `r2_ladder.py`, and by `stage_mixture.py` for the
mixture, on the same runs, members, reference, selection and closure test as the factorized
network.
- `ConcatPFN` appends θ to every particle and uses the same layer sizes, with one output
  (`LADDER_HEAD_KIND=concat`).
- `ConcatGeoMixture` is the mixture of Sec. 3.7: one network sees each generator's own parameters,
  zero-padded, with a one-hot generator label (`LADDER_HEAD_KIND=concat_geometric`).
- Late fusion (Sec. 3.7, Fig. 6) appends θ after the sum over particles: `LatePFN` in
  `concat_baseline.py`, which `bench_cost_final.py` times, and `LateGeoMixture`
  (`concat_late_geometric`) in `resel/code/r2_ladder.py`, added for the runs of `lmx_runs/arch`,
  whose scripts are not in the repository.

**The expansion of the log density ratio** (Sec. 2.2, App. A.5). Expanded about a point, the log
ratio is a sum of products of a function of the event and a function of θ. With the offset of the
pooled reference there are at most K₂ = 1 + d + d(d+1)/2 functions of the event through second
order (Eq. (2.8)): 45 for eight parameters and at most 90 for the two-generator mixture (typed).
The first d + 1, the offset and the scores, should carry most of the accuracy.
- This is a property of the log ratio, so any network that learns it inherits it. The outputs of
  the DCTR network of Stages A to D, truncated to their 3, 5, 5 and 9 leading products for
  d = 1, 2, 3 and 8, keep their closure width within 0.02 (`\SvdRankA`, `\SvdRankB`, `\SvdRankC`,
  `\SvdRankSherpa`; 0.02 typed), with 4 × 10^4 comparison events (`symmetry/rerun/specs/svd.txt`,
  `LADDER_TRUNCATE=1`).
- For the factorized network the expansion says how large K must be, which is the scan of Fig. 5:
  the width falls steeply up to K = d + 1, and for Stage D it flattens near K = 12 (typed).
- The Gaussian toy (App. A.5.1, Fig. 10, `toy_final.py`) has an exact log ratio with two terms. At
  K = 48 its closure width is 1.006 ± 0.006 (`\ToyWidthMean`, `\ToyWidthSd`) against 17.7 for
  uniform weights (`\ToyUniform`); at K = 1 it is 1.74 (`\ToyWidthKOne`), and from K = 2 to 48
  0.99 to 1.02 (`\ToyWidthScanMin`, `\ToyWidthScanMax`).

**What the factorized form gives** (Sec. 3.7).
- **Cost** (Fig. 6, `bench_cost_final.py`). For both generators of the two-generator mixture and
  all its reference events, the log ratios at one point take 0.064 s with the factorized network
  and 7 minutes with the DCTR network on one CPU process with four threads (`\CostWFacCpu`,
  `\CostWCatCpuMin`), a factor of about 6 × 10^3 (`\CostSpeedupCpu`, review). On one H200 the DCTR
  network takes 1.9 s (`\CostWCatGpu`), about 7 × 10^2 times the factorized one (`\CostSpeedupGpu`,
  review). The 2000 variations (`\EnvNdrawTwo`, the `\EnvNdraw` of `numbers.tex`) then take 127 s
  and 9.4 days (`\CostVarFacSec`, `\CostVarCatDays`). Storing a(Φ) costs 205 s on the CPU and
  0.93 s on the GPU once (`\CostOneTimeCpu`, `\CostOneTimeGpu`, review). With the derivative of one
  prediction, the factorized network takes 0.11 s (`\CostFacCpu`), and the rest of a fit with the
  moments imposed 0.4 s (`\CostRestCpu`). The comparison networks are timed with untrained
  coefficients, since the cost does not depend on them.
- **Training cost.** A training step takes about 4 ms per member on one H200, for the factorized
  network and for DCTR with one network per generator, and 6 ms for the labelled DCTR network
  (`\CostTrainStep`, `\CostTrainStepLabel`, review). A closure check of a saved network takes 7 s
  against 100 s with separate DCTR networks (`\CostStopFac`, `\CostStopSep`, review).
- **Accuracy** (Table 2). Up to eight parameters the two networks are comparable, and neither is
  better at every stage. In the seventeen-parameter mixture the factorized network gives 1.096
  against 1.261 (`\AccDenseMixFacStrict`, `\AccDenseMixCatStrict`). The paper traces the difference
  to the reference sample, 1597 events per training run against 12 000 in Stages D and E: DCTR
  trained on the Sherpa runs alone closes less well as its reference is reduced toward that of the
  mixture. Late fusion closes about as well as DCTR (typed, no number).

In short: the estimator is DCTR's. What the paper adds is the lower cost of the factorized form
after training, the derivatives in closed form, and the mixture of any number of generators with
a prior on the fractions. Each training step costs about the same as for DCTR.

## The closure test (Sec. 3.2) and Tables 2 and 3

For each observable and held-out point, the reweighted reference and an independent generator run
are histogrammed over the same binned range, both normalized, and each bin's difference z_b is
divided by its statistical uncertainty, from a bin probability estimated from both histograms and
the effective count (Σw)²/Σw² of the weighted sample. A bin is kept only when both samples have an
effective count of at least five. The closure width is sqrt((1/B) Σ_b z_b²), with B the number of
kept bins. Samples from one distribution give mean widths near 0.99 for 25 bins and 0.94 for the
five-bin baryon count (typed).
- **Fresh events only.** The main comparisons use 1.6 × 10^5 events per point (typed): each held-out
  point has four further runs with new seeds, k1 to k4, 3.2 × 10^5 events, and the scorer reports on
  a random half. None of these events entered training or the choice of the network
  (`analysis/oos`).
- **Selection events.** The original 8 × 10^4-event run of each held-out point is split in two: one
  half (the "stop" split) chooses the network, and the other half is the standard test (`Std`
  macros), which the paper no longer quotes.
- **Division by B.** The scorer (`width_of` in `r2_ladder.py`) divides by B − 1.
  `stats/make_farm_freshB.py` multiplies every stored width by sqrt((B − 1)/B), observable by
  observable, with B the result's `nbins_used`, and the macros are made from the rescaled files.
  The `\Gauss*` macros keep B − 1 and are not quoted. Selection still uses B − 1 (App. A.4).
- **Photon-free observables.** The observables leave out the ISR photons (App. A.2), which the
  network inputs keep. The nine factorized networks whose photon-free selection chose another
  checkpoint were scored again (`analysis/resel`).
- The observables are 1 − T, the multiplicity of all particles, B_tot, ρ_H, the baryon count and the
  kaon fraction (`1_minus_thrust`, `mult_total`, `B_total`, `rho_heavy`, `nbaryon`, `strange` in the
  code). Stage A is tested without the last two and Stage B without the kaon fraction. "master" in
  the result files is the mean over the observables, averaged over the points.
- The code is `width_of`, `pulls` and `make_bins` in `r2_ladder.py`, `ladder_widths_big.py` for an
  exported mixture and `eval_valid.py` for Fig. 3.

Table 2 gives the mean and the standard deviation over the three ensembles of the widths at the
held-out points (`\Acc<Set><Stage><Net>Strict[Sd]`, with `Set` `Aug` for Stages A to C and `Dense`
for the rest, and `Stage` `A`, `B`, `C`, `Sherpa`, `Herwig`, `Mix`; uniform weights
`\Acc<Set><Stage>UniStrict`):

| model | parameters | held-out points | factorized | uniform weights | DCTR network |
|---|---|---|---|---|---|
| Stage A | 1 | 6 | 1.115 ± 0.020 | 5.3 | 1.103 ± 0.011 |
| Stage B | 2 | 5 | 1.196 ± 0.011 | 10.8 | 1.152 ± 0.012 |
| Stage C | 3 | 5 | 1.094 ± 0.058 | 6.4 | 1.108 ± 0.107 |
| Stage D (Sherpa) | 8 | 24 | 1.035 ± 0.018 | 10.3 | 1.069 ± 0.007 |
| Stage E (Herwig) | 8 | 24 | 1.124 ± 0.004 | 12.2 | 1.132 ± 0.028 |
| mixture | 17 | 48 | 1.096 ± 0.019 | 10.8 | 1.261 ± 0.012 |

The factorized network gives 1.04 to 1.20 (`\AccFinalFacStrictMin`, `\AccFinalFacStrictMax`),
against 5.3 to 12.2 for uniform weights (`\AccFinalUniStrictMin`, `\AccFinalUniStrictMax`). A width
of 1.2 means residual differences of about 1 percent in a typical bin and 0.3 to 0.5 percent in
the means (`\WidthBinPercent`, `\WidthMeanPercentMin`, `\WidthMeanPercentMax`, review). The baryon
count is reproduced least accurately (Table 3): 1.18, 1.26 and 1.23 for Stages D and E and the
mixture (`\ObsDense{Sherpa,Herwig,Mix}NbStrict`). In the mixture the Sherpa points give 1.03 and the
Herwig points 1.16 (`\MixSherpaPointsStrict`, `\MixHerwigPointsStrict`).

Sec. 3.4 adds checks at points that played no part in selection. Twelve further Stage C runs give
0.84 to 1.06 for all observables but the baryon count and 1.17 for it, with 4 × 10^4 events per
point (`\MapNonbMeanMin`, `\MapNonbMeanMax`, `\MapBaryonMean`, Fig. 3). Forty-eight independent
mixture points, 24 per generator, give 1.21 against 1.13 at the held-out points, with 2 × 10^5
events per point (`\IndepMixFac`, `\IndepHeldMixFac`, review); the uniformly spread held-out points
give 1.18 and the inner ones 1.02 (`\IndepSpreadMixFac`, `\IndepInnerMixFac`, review). The code of
those 48 points (`lmx_runs/fresh`) is not in the repository.

## The learning band (Secs. 2.5 and 3.5, App. A.4)

- **Basis.** A constant and the N² = 16 products f_ij = ⟨a_i(Φ), b_j(θ)⟩ of the event function of
  member i with the parameter function of member j for the generator of the run, so 17 coefficients
  (Eq. (2.15)). The ensemble average is ω_ij = δ_ij/N, ω_0 = 0.
- **Fit.** The fit pairs 4000 of the 16 000 reserved events of every training run with 4000 events
  drawn from the reserved events of all runs, 2 880 000 events of each kind for the two-generator
  mixture (typed). The loss of Eq. (2.16) is convex, and Newton's method starts at the ensemble
  average. The covariance is C = V⁻¹UV⁻¹ (Eq. (2.19)), with each reference event's contributions
  summed before taking U. For the three-generator mixture the fit uses the reserved events of all
  1080 runs.
- **The fit is not the prediction.** The fitted combination reproduces the independent runs much
  worse than the ensemble average, closure widths 3.57 to 3.91 against 1.02 to 1.04 with 4 × 10^4
  events per point (Table 8, `\WifiWidthFit*`, `\WifiWidthMean*`). The cause is the loss itself,
  not the reference events of the other generator: pairing each run with reference events of its
  own generator still gives 2.6 to 2.9 (`\WifiOwnGenMin`, `\WifiOwnGenMax`, review). Fitted with the
  cross entropy, the coefficients close as well as the average but their covariance is far too
  small. The prediction is therefore the ensemble average, and the fit gives only C.
- **Band.** With the calculation imposed, the derivative of each generator's prediction in the
  coefficients includes the response of the shape fit and of the rate correction (Eqs. (B.13),
  (B.14)), and the mixture's variance is Σ_gg' E_ξ[ξ_g ξ_g'] g_gᵀ C g_g' (Eq. (B.17)).
- **Coverage** (Fig. 4, `wifi_coverage.py` through `oos/scripts/cov_oos.sbatch`). At the 48
  held-out points, with all 3.2 × 10^5 fresh events of each, the reweighted means of five
  observables differ from the independent runs by 0.2 to 0.7 percent (`\CovErrMin`, `\CovErrMax`).
  The root mean square of the pulls is 1.6 to 2.7 without the band and 0.42 to 0.79 with it
  (`\CovZWithout*`, `\CovZWith*`). All pulls beyond two standard deviations are at Herwig points.
  With eight members it is 1.6 to 2.3 and 0.27 to 0.42 (`\CovEight*`).
- **Number of members** (App. A.4). The thrust band is 0.35 percent of the mean for one member,
  0.86 for four and 1.2 to 1.3 from eight to thirty-two, while the error of the ensemble average
  stays near 0.3 percent (`\BandThrustOne`, `\BandThrustFour`, `\BandThrustBig*`, `\LearnErrThrust`,
  review). At the 48 independent points the pulls with the band of four members have root mean
  squares 0.38 (Sherpa) and 1.11 (Herwig), and with eight 0.21 and 0.52 (`\CovFresh*`, review). The
  code of this study (`lmx_runs/nconv`) is not in the repository.
- **Code.** `wifi_embed.py` (the basis, run at the end of `symmetry/train_mixgeo.sbatch`),
  `wifi_fit.py` (Newton and the sandwich covariance), `wifi_diag.py` (Table 8), `wifi_coverage.py`,
  and for three generators `g3/app/wifi_{embed,fit,diag}_g3.py` (`g3/app/wifi.sbatch`).
  `release/models/MIX17_wifi.npz` is a copy of `output/wifi_MIXGEOV3S9_fit.npz`, and
  `release/models/MIX26_wifi.npz` of the cluster's `app/output/wifi_G3X9s0_fit.npz`.

## The prior and the comparison with variations (Sec. 4, Apps. A.6 and C.1)

- **Prior** (Sec. 4.1). Each generator parameter is uniform over its range (Tables 6 and 7). The
  fractions follow a Dirichlet distribution with parameters 2ξ̄_g (Eq. (A.5)), with ξ̄_g = 1/3 for
  the three generators: two equally weighted generators then get ξ uniform on [0, 1], and splitting
  a generator into identical copies leaves the predictions unchanged. Eq. (4.1) writes the uniform
  priors in Gaussian coordinates. The code is `g3/app/g3lib.py` (`dirichlet`, `draws`) and
  `gentune.bands.lhs_nodes`, `gentune.mixture.share_moments` in the release.
- **Linear propagation** (Sec. 4.3). Eq. (4.4) is the covariance of one generator's predictions and
  Eq. (4.5) its average over any prior on the fractions; Eq. (4.6) is the two-generator case and
  Eq. (A.8) the Dirichlet prior, with E[ξ_g ξ_g] = 5/27 and E[ξ_g ξ_h] = 2/27 at G = 3
  (`g3lib.py` docstring).
- **Sampled variations** (Sec. 4.2, App. C.1). The generator band of Sec. 4 is the standard
  deviation over 6000 draws on a Latin hypercube (`\EnvNdraw`, g3), and App. C.1 compares it with
  the linear covariance for the boxes `full`, `tune` (each range a third of its width around the
  default tunes, narrowed symmetrically where it would leave the box, the fractions keeping their
  prior), and each generator alone. A further 1000
  draws on the full box (`\EnvNref`, g3) differ from the first by up to 11 percent in standard
  deviation and 0.05 in correlation (`\EnvNoiseSd`, `\EnvNoiseCorr`, g3).
- **Results** (App. C.1). Near the default tunes the linear bands agree with the sampled ones to
  within 6 percent for the mixture (`\EnvTuneSd`, g3) and 6, 4 and 15 percent for Herwig, Pythia
  and Sherpa alone (`\EnvHerwigSd`, `\EnvPythiaSd`, `\EnvSherpaSd`, g3), and the correlations to
  within 0.04 (`\EnvTuneCorr`, g3). Over the full box the linear bands range from 7 percent too wide
  at the pivot bin of thrust to 57 percent too narrow (`\EnvFullBinWider`, `\EnvFullBinNarrower`,
  g3), and the sampled mean shifts by up to 0.6 standard deviations (`\EnvFullShift`, g3), so the
  application samples the generator band. The linear learning band agrees with its sampled spread
  to within 6 and 5 percent for the tune-sized ranges and the full box (`\EnvLearnTune`,
  `\EnvLearnFull`, g3). Linearizing the Gaussian coordinates instead would widen the combined
  bands by 29 to 40 percent (`\EnvZMin`, `\EnvZMax`, g3).
- **Code.** `g3/app/envelope_g.py` (`g3/app/chain_env.sbatch`, one box per job, seed 11) writes
  `envelope_test_G3X9s0_<box>_lin.{json,npz}`, and `figs_g3.py envelope` draws Figs. 12 and 13.
  `envelope_test.py` and `plot_envelope.py` are the two-generator version, with 2000 draws, which
  the paper no longer shows.

## The maximum-entropy weights and the bands (Sec. 5, App. B)

- **Maximum-entropy weight** (Sec. 5.1). p = q e^{λ·m}/Z (Eq. (5.2)) solves the penalized problem
  of Eq. (5.4). The multipliers minimize the convex function of Eq. (B.11), whose penalty carries
  P_0² Σ_c with P_0 the generator's window fraction before the fit, by Newton's method.
  `gentune.maxent.impose` does this in numpy and reproduces `Model.tilt_on` of `directlib.py` to
  float64 rounding (its docstring); `gentune.mixture.impose` applies it to each generator alone.
- **Constraints** (Sec. 5.2). Fourteen functions h_ab = (τ^a ln^b τ − c_ab) I_W(Φ) with
  1 ≤ a + b ≤ 4 (Eq. (5.5)) in the window W: 0.05 ≤ τ < 1/3. With five to twenty-seven moments
  instead, the window bins change by at most 0.3 percent (`\MomSetChangeMax`, g3).
- **Rate matching** (Sec. 5.2). The calculation also gives the fraction of all events in the window
  (Eq. (5.6)), about 45 percent at the nominal input (`\RateWindowFraction` = 44.86, g3). After the
  moment fit the weights inside and outside the window are rescaled to that fraction (Eq. (5.7);
  `gentune.maxent.match_rate`), which keeps the conditional shapes on both sides. Both steps run on
  each generator before mixing. Each theory variation changes the moments and the rate together.
  The targets are `deposit/targets_thrust_rate_shape.npz`, written by
  `rate_matching_targets.py --release-targets`.
- **Hadron level of the measurements** (App. A.2). Each generator's prediction is multiplied by its
  ratio of the measurement's hadron level to ours, bin by bin for DELPHI and for the mean of 1 − T
  for OPAL, after imposing and before mixing: `conventions/factors.json` (two generators) and
  `g3/app/inputs/factors_g3.json` (three).
- **Calculation** (App. B.1). ARES NNLL matched to EERAD3 at O(α_s²) in the log-R scheme, with the
  dispersive shift of `np_shift.py`, a_τP = 0.0093 at the fixed point (`\CalcShift`, g3).
  `targets_nlo_point.py` (`THRUST_ORDER=2`), at the point of `output/calc_point.json`, gives
  `output/thrust_targets_nlo_point.npz`: the moments, the window fraction, the five perturbative
  variations (μ_R and x_V up and down in log-R, and modified-R at central scales), the three
  variations of the dispersive model (the Milan factor up and down by twenty percent, and dropping
  the subtraction term of order α_s³), and Σ_c of Eq. (B.9) with ε = 2 × 10^-3 (typed;
  `FLOOR_REL` in `gentune/maxent.py`). `calc_bins.py` bins the calculation in the ALEPH and DELPHI
  bins (Fig. 11), and `calc_vs_delphi.py` compares it with the data.
- **The four components** (Table 4). Generator: the standard deviation over 2000 points of a
  Latin hypercube over the full priors, seed 11, with both matching steps repeated at each point
  (`\TbNodes`, g3). Theory: at the default tunes, each variation imposed on each generator, the
  signed displacements combined with Eq. (B.15), and the variance averaged over the prior on the
  fractions on a grid of the triangle (`gentune.bands.theory_band_mix`). Learning: linear, at the
  default tunes, averaged over the fractions (Eq. (B.17)). Statistical: at the default tunes and
  equal fractions, from the influence of each reference event (Eq. (B.19)). The combined band adds
  the four in quadrature (Eq. (5.8)).
- **Code.** At three generators, `g3/app/rate_shape_g.py` (`g3/app/chain_rate.sbatch`) computes
  the predictions and the four components, `g3/app/rate_shape_outputs_g.py` writes the result files
  and the `\Rate*` macros, and `g3/app/review_g.py` the `\Mom*` checks. Their two-generator
  originals are `rate_matching_paper.py`, `rate_matching_outputs.py` (`rate_numbers.tex`, whose
  macros `numbers_g3.tex` all replace), `plot_before_after_distributions.py` and
  `check_rate_matching.py`, with outputs in `output/rate_shape/`. `three_bands.py`,
  `theory_variations.py` and `band_checks.py` are the shape-only prescription of an earlier draft,
  whose `\Tb*` macros the paper no longer prints; the `\Tb*` of the calculation alone
  (`\TbNodes`, `\TbCalcBelow*`, `\TbAleph*`, `\TbWinFracCalcApart`) come from `numbers_g3.tex`.
- **Results** (Sec. 5.3, all g3). In the twelve DELPHI bins between τ = 0.05 and 0.30, matching
  reduces the generator band from 4.7 to 13 percent of the prediction to 0.085 to 0.59 percent
  (`\RateBinGenBeforeMin`, `\RateBinGenBeforeMax`, `\RateBinGenMin`, `\RateBinGenMax`). The theory
  band is 2.1 to 5.8 percent upward and 5.4 to 19 percent downward (`\RateBinTheoryUp*`,
  `\RateBinTheoryDown*`), at least 99 percent of the combined variance in every bin
  (`\RateTheoryShareMin`). Before matching Herwig lies up to 24 percent below DELPHI, Sherpa and
  Pythia within 5.5 and 5.4 percent, and the generators differ by up to 28 percent; after it they
  agree to 1.9 percent (`\RateHerwigBeforeDevMax`, `\RateSherpaBeforeDevMax`,
  `\RatePythiaBeforeDevMax`, `\RateGenDiffBefore`, `\RateGenDiffAfter`). The matched mixture lies
  within 3.3 percent of DELPHI up to τ = 0.25 (`\RateMixAfterExcessMax`), and the bin from 0.25 to
  0.30 lies 5.3 percent below, 1.5 combined standard deviations (`\RateLastInternalDeficit`,
  `\RateLastInternalPull`), as the calculation, 1 to 6 percent below DELPHI between τ = 0.2 and 0.3
  (`\TbCalcBelowTopMin`, `\TbCalcBelowTopMax`).
- **Means** (Sec. 5.3, App. C.4, all g3). The mean of 1 − T in OPAL's final state is 0.06611
  +0.00134 −0.00383 (`\RateThrust`, `\RateThrustUp`, `\RateThrustDown`) against 0.0667 ± 0.0007
  (typed). The charged multiplicity is 18.17 with a generator band of 0.56 (`\RateNch`,
  `\RateNchGen`) against L3's 18.6 ± 0.1 (typed), 0.79 combined standard deviations apart
  (`\RateNchDataPull`). Matching moves it from 18.01 (`\RateNchBefore`) while its generator band
  only narrows from 0.69 to 0.56 (`\RateNchGenBefore`, `\RateNchGenAfter`): particle production at
  fixed thrust stays a generator prediction. The window fraction has a theory band of +4 and −7.2
  percent (`\RateTheoryRateUp`, `\RateTheoryRateDown`) and no other component.

## Three generators (Secs. 4 and 5, Apps. A.1, B and C)

- **Pythia** (App. A.1, Table 6). Stage P is Pythia 8.317 with its pT-ordered shower and Lund
  strings, eight parameters around the Monash 2013 tune, 360 training points and 24 held-out
  points from an independent design (typed). The design is `g3/designs/stageP_design.csv`, run ids
  40000 to 40359 and 40400 to 40423 (`docs/REPRODUCE.md`). The seven built-in e+e- tunes, run with
  2.4 × 10^5 events each, lie between 0.44 and 0.70 of the way across the range spanned by the box
  (`\PyTuneEvents`, `\PyTuneMin`, `\PyTuneMax`, review; `g3/scripts/tune_compare.py`).
- **The mixture.** Twenty-six parameters, eight per generator and two fractions; a third parameter
  network for Pythia; 1080 pure training runs; 1597 reference events per run, 1 724 760 in all
  (typed). Three trainings, `G3X9s0`, `G3X9s1` and `G3X9s2` (`g3/scripts/train_p.sbatch` with
  `MODE=g3`, `STEPS=648000`, `REF_TOTAL=1725000`), export `MIXG3X9s<k>_*`.
- **Closure** (Sec. 4). At the 72 held-out points, with fresh events and widths divided by B, the
  three trainings give 1.120 ± 0.020 against 11.5 for uniform weights (`\AccThreeMixFacStrict`,
  `\AccThreeMixFacStrictSd`, `\AccThreeMixUniStrict`, g3); 1.124 at the Sherpa and Herwig points
  and 1.11 at the Pythia points (`\ThreeMixSherpaHerwigPointsStrict`,
  `\ThreeMixPythiaPointsStrict`, g3). `g3/app/g3_closure.py` makes these from the scorings, and its
  check on the two-generator files reproduces `numbers.tex`.
- **The application** uses `G3X9s0`. The cluster chain is `g3/app/submit_g3x.sh`: `prep.sbatch`
  (reference bundles, replay checks, convention factors), `wifi.sbatch`, `chain_rate.sbatch` (the
  2000 points of Sec. 5) and `chain_env.sbatch` (6000 draws per box, App. C), all into
  `app/output/G3X9s0N6000`. The prior of Herwig's shower coupling ends at 0.119 (`G3_PRIOR` in the
  two chain scripts); the paper's run with it is `lmx_runs/cap119/run`, and the cluster's
  `G3X9s0N6000` is the earlier run over the trained box. On a laptop with the VPN,
  `SRC=symmetry-direct:/mnt/beegfs/bassi/reweighting/lmx_runs/cap119/run bash analysis/g3/app/finish_g3.sh
  G3X9s0 G3X9s0N6000` fetches it into `analysis/output_g3_G3X9s0N6000`, writes the result files of Sec. 5,
  `numbers_g3.tex` and the paper's `figs/g3/`. `g3/app/check_g3.py` checks a finished chain, and
  `g3/app/val_g2.sbatch` with `compare_g2.py` ran the same chain on the released `MIX17` files:
  every array agrees with the two-generator outputs to 1.8e-8 (`g3/README.md`).
- **Release.** `MIX26` (`release/STAGES.md`), packaged by `g3/release/package_release_g3.py`, with
  `deposit/reference_MIX26.npz` in 30 parts (`release/tools_build_reference_g3.py`) and
  `release/examples/paper_numbers_MIX26.json` (`g3/release/make_paper_numbers_g3.py`).

## Map of the code

| file | role |
|---|---|
| `r2_ladder.py` | the networks (`CondPFN`, `MixturePFN`, `GeoMixturePFN`, `ConcatPFN`, `ConcatGeoMixture`), training, checkpoint selection, the temperature fit, the closure statistic, scoring a saved model (`LADDER_SCORE_FROM`, `LADDER_SCORE_T`), the truncation test (`LADDER_TRUNCATE`) |
| `stage_mixture.py`, `mixture_cfg.py` | the training of the mixture and the configuration of its data sets |
| `ladder_widths_big.py`, `rebuild_ref_lowmem.py` | the closure of an exported mixture, and its reference bundle |
| `eval_valid.py`, `xp_null.py` | Fig. 3, the Stage C map, and its dotted tick |
| `make_dataset_v3.py`, `make_abc_strict.py`, `make_orig48.py`, `make_orig_h400.py`, `make_pure_dataset.py` | the data sets |
| `beam_photons.py`, `photon_free_data/`, `score_obs.py` | the rule that finds the ISR photons, the photon-free copies of the data, and the photon-free observables at scoring time |
| `conventions/` | the factors to the hadron levels of the measurements (`factors.json`, `README.md`) |
| `wifi_embed.py`, `wifi_fit.py`, `wifi_diag.py`, `wifi_coverage.py` | the learning band of the two-generator mixture |
| `directlib.py` | `Model`: the export reader, the weights and their derivatives, the maximum-entropy weight, the χ² to the LEP data |
| `output/calc_point.json`, `thrust_chain.py`, `np_shift.py`, `match_v3.py`, `targets_nlo_point.py`, `calc_bins.py`, `calc_vs_delphi.py` | the thrust calculation and its comparison with the data (App. B.1) |
| `rate_matching_paper.py`, `rate_matching_outputs.py`, `rate_matching_targets.py`, `check_rate_matching.py`, `plot_before_after_distributions.py` | the rate-and-shape application at two generators, and the rate targets of the release |
| `envelope_test.py`, `plot_envelope.py`, `check_linear_mix.py` | the comparison with 2000 variations at two generators, and its independent check |
| `three_bands.py`, `theory_variations.py`, `band_checks.py` | the shape-only bands of an earlier draft |
| `toy_final.py` | the Gaussian toy (App. A.5.1, Fig. 10) |
| `kscan_submit.sh`, `kscan_collect.py`, `widebox_submit.sh`, `widebox_collect.py` | the number-of-terms scan (Fig. 5) and the wide coupling scan |
| `bench_cost_final.py`, `fig_cost.py` | the cost at one parameter point (Fig. 6) |
| `trunc_frac.py`, `param_count.py`, `single_members.py`, `run_crosscheck_seeds.sh`, `gauss_ref.py` | `\TruncMaxPercent`, and checks the paper no longer quotes |
| `phase2tools/make_numbers.py` | every macro of `numbers.tex` |
| `phase2tools/make_numbers_g3.py` | every macro of `numbers_g3.tex`: a G = 3 copy of `make_numbers.py` for Sec. 5 and Apps. B and C, with the same macro names where the quantity is the same |
| `figs_r8.py` | the data figures of the two-generator part, Figs. 3 to 6 and 10 (`map`, `coverage`, `kscan`, `cost`, `toy`) |
| `figs_g3.py` | the figures of the three-generator chapter, Figs. 7, 8, 9, 11, 12, 13 and 14, a G = 3 copy of the `figs_r8.py` figures drawn from the G = 3 result files |
| `g3/` | the three-generator chapter as it ran on Symmetry (`g3/README.md`): `scripts/` (Pythia runs, data sets, training, scoring), `designs/` (the 384 Pythia points), `app/` (the application of Secs. 4 and 5 and App. C), `release/` (the release of `MIX26`) |
| `g3/release/make_paper_numbers_g3.py` | `release/examples/paper_numbers_MIX26.json`, the paper's numbers that `reproduce_paper.py --stage MIX26` compares with, from `three_bands_G3X9s0_lin.npz` |
| `output_g3_G3X9s0N6000/` | what `finish_g3.sh` wrote for the paper: `numbers_g3.tex`, the figures of `figs/g3/` and the chain's outputs in `G3X9s0N6000/` |
| `oos/` | the strict test on fresh events only: the data folders, the scoring at calibration constant 1, the learning-band comparison and the collection (`oos/README.md`) |
| `stats/` | the division of the closure width by B (`make_farm_freshB.py`), and `stats_bias.py`, the per-bin and mean differences behind `\WidthBinPercent` |
| `resel/` | checkpoint selection with the photon-free observables: every quoted network trained again (`make_specs.py`, `train_resel.sbatch`), the checks, the rescoring of the nine that moved (`rescore/`), and `release_E/`, which packaged the released `E` again |
| `package_release.py`, `make_stage_table.py`, `precision_gap.py`, `closure_vs_distance.py`, `fit_accuracy_law.py` | the released networks `E`, `F` and `MIX17` |
| `release/` | the released networks with a numpy-only reader (`gentune`), parameter boxes in `release/STAGES.md`, parameter order in `release/gentune/axes.py`, the generator scripts |
| `release/examples/reproduce_paper.py` | the end-to-end check of the release: it reweights the deposited reference sample, imposes the thrust moments and window rate, and compares every prediction and band with the paper's (`MIX26` by default, `--stage MIX17`) |
| `symmetry/` | the batch scripts of the two-generator run (`symmetry/rerun/` the scoring side, `symmetry/release/` the deposit) |
| `compute_efps.py`, `compute_shapes_only.py`, `extract_particles_full_flavor.py` | the event shapes and the particle inputs from HepMC |
| `rivet_ref/`, `lepcov/lepdata_cov.py`, `fit_alpha0.py` (its `lepdata` reader) | the LEP measurements |

## Names in the paper and in the code

| paper | code |
|---|---|
| Stages A, B, C | `A`, `B`, `C`. Densified designs `gen/designs/stage{A,B,C}_design_aug.csv`, runs in `gen/data_abc`, `DESIGN_TAG` `augfull` (and `aug`), exports `<S>_P2augfull<net><k>`, macros `\Acc/ObsAug*` |
| Stage D (Sherpa, eight parameters) | `E`. Design `stageE_design_v3all.csv`, `DESIGN_TAG` `v3full`, exports `E_P2v3full<net><k>`, macros `*DenseSherpa*`, released as `E` |
| Stage E (Herwig, eight parameters) | `F`. Design `stageF_design_v3all.csv`, exports `F_P2v3full<net><k>`, macros `*DenseHerwig*`, released as `F` |
| Stage P (Pythia, eight parameters) | `P`. Design `g3/designs/stageP_design.csv`, data `data_p_nb`; released only inside `MIX26` |
| the seventeen-parameter mixture, factorized | `MIX`. `MIXGEOV3S9`, `MIXGEOV3S9s1`, `MIXGEOV3S9s2` (linked as `MIXP2v3fullfac0` to `2`), runs in `data_stagePURE17_v3`, macros `*DenseMix*`, released as `MIX17` |
| the seventeen-parameter mixture, DCTR network | `MIXP2v3fullcat0` to `2` |
| the three-generator mixture | `G3X9s0`, `G3X9s1`, `G3X9s2`, exports `MIXG3X9s<k>_*`, head `geometric3`, data `data_g3_nb`, macros `*ThreeMix*` and `numbers_g3.tex`, released as `MIX26`. The application's run is `G3X9s0N6000` |
| the three ensembles | seeds 0, 1 and 2 (`LADDER_SEED_OFFSET` 0, 1000, 2000): `_s<k>` in the result files, `<net><k>` in the exports, `s1` and `s2` in the mixture tags, `One`, `Two`, `Three` in the macros |
| factorized and DCTR network | `fac` and `cat` |
| the closure test on fresh events | `strict` or `Strict` in file and macro names. Data `oos/data/abc_f320_nb`, `oos/data/v3_f320_nb` and `data_g3_f320_nb`; results `output/oos/<name>.json` in RUN and `run/output/score_G3X9s<k>_strict.json` in `lmx_runs/pythia`, on the cluster |
| the selection events | the "stop" split; the other half of the original run is the "report" half, the standard test (`Std`, not quoted) |
| mixing fraction ξ | `f`, the last component of θ (`fraction` in the release) |
| the fractions of three generators | the shares (x_H, x_P), the last two components of θ (`fraction_herwig`, `fraction_pythia` in the release) |
| the arithmetic (linear) mixture | `MIX=linear`, outputs ending in `_lin` |
| calibration constant | the temperature `T` (`temperature` in the result files and exports), fixed at 1 for every number of the paper |
| ISR photons | "the photons radiated by the beams", `BEAM_PHOTONS=remove`, data folders ending in `_nb` |
| shower coupling α_s^sh | `ALPHAS(MZ)` in Sherpa, `AlphaIn` in Herwig, `TimeShower:alphaSvalue` in Pythia (`alphas`, `alpha_fsr` in the designs) |
| the wide coupling scan | stage `W`, `DESIGN_TAG` `wb18single`, `wb18pool`, `wb18local<run>` |
| the number-of-terms scan | `DESIGN_TAG` `augK<K>` (Stages A to C) and `v3K<K>` (Stage D) |
| `P2` in the tags | the rerun of every model at the training standard of the paper |

The macro sets `Grid`, `Orig`, `Lc` (the learning curve), `Calib`, `Kappa`, `Gauss`, `Pfn`,
`Single`, the `Std` widths and the `\Tb*` that `numbers_g3.tex` does not replace are written by
`make_numbers.py`, but the paper quotes none of them. App. A.4 says only that the tested extensions with more training
resources also leave residual errors.

## Re-running

- `docs/REPRODUCE.md` maps every figure, table and number to its command and inputs, and its
  section "Three generators" and the READMEs of `g3/`, `oos/`, `stats/` and `resel/` give the later
  steps. Its two-generator figure and table maps use an older numbering; this file follows
  `main.aux`.
- From the repository alone, `numbers_g3.tex` comes out identical to the paper's, 163 macros:
  `T=output_g3_G3X9s0N6000/G3X9s0N6000; INDIR=$T/rate_shape ENV_DIR=$T OUTDIR=<dir> THREE_TAG=G3X9s0
  ENV_TAG=G3X9s0 REVIEW_TEX=g3/app/inputs/review_numbers_published.tex python phase2tools/make_numbers_g3.py`.
  `G3DIR=$T/rate_shape TAG=G3X9s0 ENV_DIR=$T R8_OUT=<dir> python figs_g3.py` draws the figures of
  the chapter. These are the last two steps of `g3/app/finish_g3.sh`. The figures need a LaTeX
  installation, which `environment.yml` does not provide.
- The paper's `numbers.tex` cannot be made from the repository alone. It is `make_numbers.py` with
  `NUMBERS_TEST=1` and `SUFFIX=_lin` on the rescaled results of the cluster,
  `$L/stats/farm_reselB/output` with `L=/mnt/beegfs/bassi/reweighting/lmx_runs`
  (`stats/numbers_test_reselB_k1.tex`), and only its comment lines differ from that file.
  `output/numbers/numbers_lin.tex` is the paper's `numbers.tex` before the fresh-event test, the
  photon-free selection and the division by B. How Figs. 3 to 5 were drawn from the rescaled files
  is not recorded.
- With the deposit joined in `analysis/release` (`deposit/README.md`),
  `python examples/reproduce_paper.py --reference reference_MIX26.npz --targets targets_thrust_rate_shape.npz`
  reproduces the application's central predictions and bands with numpy alone and compares them
  with the stored outputs at a relative tolerance of 10^-6; `--points 0` checks the central point
  alone. `python -m gentune.selftest models` is the release self-test.
- From the repository alone you can also redo the thrust calculation (`targets_nlo_point.py`,
  `calc_bins.py`, `calc_vs_delphi.py`), from which `figs_g3.py aleph` draws Fig. 11. The scripts
  that read the LEP measurements need `RIVET_REF=rivet_ref`, otherwise they look for a local Rivet
  installation.
- Everything else needs the network exports and event samples of `docs/DATA.md`, which are not in
  git and are available on request until they are archived with the paper.
- The batch scripts of `symmetry/`, `g3/`, `oos/`, `resel/` and `stats/` keep the cluster paths of
  their runs. The two-generator run is `RUN=/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code` and
  the three-generator one `lmx_runs/pythia`. The older batch scripts in `symmetry/` change to
  `${MAXENT_DIR:-/mnt/beegfs/bassi/reweighting/maxent_code}`; set `MAXENT_DIR` to your `analysis/`
  folder and submit from there with `--export=ALL`.
- Training needs the samples and a GPU, and it writes its exports and result files under the
  published names.

## Things to know

- Every event shape is computed with the exact thrust axis (`compute_efps.py`, App. A.3). The
  network inputs use the axis of an iterative search (`extract_particles_full_flavor.py`). Every
  sample of the paper was extracted this way.
- The ISR photons are removed from every observable and kept in the network inputs. The event
  shapes are corrected by the difference of two reconstructions from the stored features, with and
  without the identified photons (App. A.3). A script with `BEAM_PHOTONS=remove` stops on a
  reference bundle that `output/bundle_rule.json` does not list.
- Every distribution is the fraction of all events in each bin over its width, and every mean is
  over all events.
- Do not change `r2_ladder.py`. Its checksum identifies the code that produced the stored results,
  so it still divides by B − 1 and the rescaling lives in `stats/`. `g3/scripts/r2_ladder.py` and
  `resel/code/r2_ladder.py` are copies with additions, each described in its header or README.
- Never use a mixture head at an interior fraction or share for a prediction of the paper. The
  paper's prediction mixes the generators' own predictions linearly.
- `phase2tools/make_numbers.py` writes `numbers.tex` and `numbers.json` next to itself, or
  `numbers_lin.*` in `OUTDIR` with `SUFFIX=_lin`. `make_numbers_g3.py` writes `numbers_g3.tex` and
  `numbers_g3.json` in `OUTDIR`. Do not change the text they write: the paper's macros must stay
  identical to their output, and `numbers_g3.tex` is copied into the paper unchanged.
- A few numbers of the paper are typed rather than written by a script. `review_numbers.tex` holds
  those from the checks of the review, each with its source in a comment; many of those sources
  are on the cluster (`lmx_runs/arch`, `nconv`, `fresh`, `pythia/tunes`). Others are typed in
  `main.tex`, for example K = 48, the Milan factor 1.490 and ε = 2 × 10^-3.
- `python figs_r8.py map` takes the dotted tick of Fig. 3 from the `mean` of `output/xp_null.json`.
  `XP_NULL` overrides it.
- Hadron rates are where the accuracy runs out. The baryon count closes worst in the larger models
  (Table 3, Fig. 3(b)), and Herwig closes worse than Sherpa.
- The run number is the generator seed, except run 32077 (seed 5032077,
  `gen/designs/seed_overrides.csv`). The extensions of a held-out run use run + k × 10^6.
- External codes are not included: Sherpa 3.0.4, Herwig 7.3.0, Pythia 8.317 (from CVMFS,
  `g3/scripts/pythia_env.sh`), ARES and EERAD3 1.0. The README lists the versions, and the patches
  are in `ares_recovered/` and `eerad3/`.
- `make_dataset_v3.py`, `make_abc_strict.py`, `kscan_submit.sh` and `widebox_submit.sh` take their
  paths from `MAXENT_DIR` and its parent, with the Symmetry copy as default. The two submit scripts
  keep the flat layout of Symmetry, where the batch scripts sit in the analysis folder, and submit
  them by name from there, so elsewhere they need `cp symmetry/*.sbatch .` first.
- The top-level `README.md` and `release/README.md` still give the paper's earlier title.

## Earlier drafts (not in the paper)

- Earlier drafts, titled *Combined Uncertainties from Event Generators and Precision QCD*, were at
  two generators throughout. They fitted a calibration constant κ (the weight e^{f/κ}; `\KappaMin`,
  `\KappaMax` are still written), took the strict test on the original run pooled with its four
  extensions, divided the width by B − 1, kept the ISR photons in the observables, compared the
  linear covariance with 400 and later 2000 variations, and imposed only the moments
  (`three_bands.py`). The first of them mixed the generators geometrically (`MIX=geometric`,
  outputs without `_lin`); its guide is `git show 98c0421:CLAUDE.md`.
- An earlier draft fitted α_s(M_Z) and α_0 to the thrust distributions of ALEPH, DELPHI and OPAL
  and the L3 multiplicity with the generator parameters profiled. Its code stays in the repository
  (`make_sec6_numbers.py`, `profile_column.py`, `polish_parallel.py`, `profile_rows.py`,
  `bands_exact.py`, `surface_rows.py`, `pseudo_rows*.py`, `fit_summary_direct.py`,
  `fig_anchored_fit.py`, `run_mixgeo_local.sh`, `fig_three_bands*.py`, `figs_pro.py`,
  `wifi_scan_table.py`, and the batch scripts in `perlmutter/` and `farm/`). Commit 98c0421 holds
  its result files, and its guide is `git show 1d66811:CLAUDE.md`.
