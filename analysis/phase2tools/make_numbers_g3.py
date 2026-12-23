"""The numbers of the final chapter at three generators (Sherpa, Herwig, Pythia): numbers_g3.tex and numbers_g3.json.

A G = 3 copy of make_numbers.py for the macros of Sec. 5 (Application: imposing a precision calculation), App. B
(Thrust calculation and uncertainty propagation) and App. C (Propagation checks and detailed predictions). The rest
of the paper stays at two generators and keeps make_numbers.py. Same macro names where the quantity is the same:
  Env*    the envelope tests (make_numbers.py's block, verbatim), from the G = 3 boxes of app/envelope_g.py: full and
          tune (the shares flat on the triangle), tune_<g> and full_<g> for each generator alone. The prior-only
          comparisons only: the application is the rate-and-shape prescription, so the EnvAfter* macros (the
          calculation imposed inside the envelope test, of the earlier prescription, not in the text) are not written.
  Rate*   the rate-and-shape results (rate_numbers.tex of app/rate_shape_outputs_g.py), copied in
  Calc*, Tb* (those of the chapter)   the calculation against DELPHI and ALEPH, which no generator enters; computed with
          make_numbers.py's lines from the same calculation files (calc_vs_delphi_MIXGEOV3S9_lin.json and
          calc_bins_nlo_point.json of the published results) and the G = 3 three_bands json (alpha_s, alpha_0, nodes)
  Mom*, CalcRefit*, CalcBmass*, LowBin*   the chapter's review numbers: the moment pulls and the moment-set check
          recomputed at G = 3 (review_<THREE_TAG>.tex of app/review_g.py); the calculation-only and default-tune ones
          copied from the published review_numbers.tex (REVIEW_TEX, default OUTDIR/review_numbers_published.tex)
New macros, for Pythia only: MomResidPythiaBefore, EnvPythiaSd (Pythia alone, tune-sized box), EnvPythiaFull{Sd,BinMin,BinMax,MeanMin,
MeanMax,Corr,Shift,BinWider,BinNarrower,BinWiderN} (Pythia alone, full box), RateMaxWeightPythia,
RatePythiaBeforeDevMax, RatePythiaAfterDevMax, RatePeakPythiaBefore; and PythiaBox* (the Pythia ranges, P_meta.json).

    INDIR=<G = 3 results> ENV_DIR=<G = 3 envelope files> G2DIR=<published results> OUTDIR=output_g3 \\
        THREE_TAG=G3S9s0 ENV_TAG=G3S9s0 python phase2tools/make_numbers_g3.py
INDIR holds three_bands_<THREE_TAG>_lin.json/.npz, rate_numbers.tex and review_<THREE_TAG>.tex; ENV_DIR envelope_test_<ENV_TAG>_<box>_lin.json/.npz;
G2DIR (default analysis/output) calc_vs_delphi_MIXGEOV3S9_lin.json and calc_bins_nlo_point.json. As make_numbers.py
with SUFFIX=_lin (E11), every input must be at the full size (2000 points and draws, 1000 further draws on the full
box) and every macro of the chapter must be written, or nothing is written; NUMBERS_TEST=1 (tests) writes anyway and
marks the output as a test."""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get('INDIR') or sys.argv[1]
ENV = os.environ.get('ENV_DIR', D)
G2 = os.environ.get('G2DIR', os.path.join(os.path.dirname(HERE), 'output'))
OUTD = os.environ.get('OUTDIR') or os.path.join(os.path.dirname(HERE), 'output_g3')
THREE_TAG = os.environ.get('THREE_TAG', 'G3S9s0'); ENV_TAG = os.environ.get('ENV_TAG', THREE_TAG)
PMETA = os.environ.get('P_META')
NUMBERS_TEST = os.environ.get('NUMBERS_TEST', '') == '1'
SFX = '_lin'
FULL_SIZE, FULL_NREF = 2000, 1000
GENS = (('sherpa', 'Sherpa'), ('herwig', 'Herwig'), ('pythia', 'Pythia'))
REFUSED, READ = [], set()
numbers, macros = {}, []


def refuse(path, why):
    if (path, why) not in REFUSED:
        REFUSED.append((path, why))


def need(path, what):
    if os.path.exists(path):
        return True
    refuse(path, f'missing: {what}')
    return False


def jl(path):
    READ.add(path)
    return json.load(open(path))


def check_size(path, d):
    name, keys = os.path.basename(path), set(d.files if hasattr(d, 'files') else d)
    for k in ('hypercube_size', 'nodes_evaluated', 'draws_generated', 'n_events_test'):
        if k in keys:
            refuse(path, f'made at a reduced size ({k} = {d[k]})')
    size = lambda k: len(d[k]) if hasattr(d, 'files') else int(d[k])
    if name.startswith('three_bands_') and 'nodes' in keys and size('nodes') < FULL_SIZE:
        refuse(path, f'{size("nodes")} points, not {FULL_SIZE}')
    if name.startswith('envelope_'):
        n = size('Y_joint') if hasattr(d, 'files') else d['ndraw']
        if n < FULL_SIZE:
            refuse(path, f'{n} draws, not {FULL_SIZE}')
        if not hasattr(d, 'files') and d.get('box') == 'full' and d['nref'] < FULL_NREF:
            refuse(path, f'NREF = {d["nref"]} further draws on the full box, not {FULL_NREF}')


def jload(path):
    d = jl(path)
    assert d.get('mix') == 'linear', f'{path} does not hold the linear mixture (mix = {d.get("mix")!r})'
    check_size(path, d)
    return d


def zload(path):
    READ.add(path)
    z = np.load(path)
    assert 'mix' in z.files and str(z['mix']) == 'linear', f'{path} does not hold the linear mixture'
    check_size(path, z)
    return z


def sig(v, n=2):
    """make_numbers.sig with SUFFIX=_lin."""
    if v == 0 or not np.isfinite(v):
        return '0'
    e = int(np.floor(np.log10(abs(v))))
    if e < -4:
        m = round(v/10**e, n - 1)
        if abs(m) >= 10:
            m, e = m/10, e + 1
        return f'\\ensuremath{{{m:.{n-1}f}\\times10^{{{e}}}}}'
    if abs(float(f'{v:.{max(n - 1 - e, 0)}f}')) >= 10**(e + 1):
        e += 1
    return f'{v:.{max(n - 1 - e, 0)}f}'


def textmacro(name, text):
    macros.append(f'\\newcommand{{\\{name}}}{{{text}}}')


# ---- the calculation against the data (make_numbers.py's lines; no generator enters) -------------------------
f3 = f'{D}/three_bands_{THREE_TAG}{SFX}'
tb = {}
if all([need(f3 + e, 'the three bands of Sec. 5 at G = 3 (rate_shape_outputs_g.py)') for e in ('.json', '.npz')]):
    d3 = jload(f3 + '.json'); z3 = zload(f3 + '.npz')
    textmacro('CalcAlphas', f'{d3["calc"]["alpha_s"]:.4f}'); textmacro('CalcAlphaZero', f'{d3["calc"]["alpha_0"]:.3f}')
    textmacro('TbNodes', str(d3['nodes']))
    numbers['generators'] = d3.get('generators')
    fcd = f'{G2}/calc_vs_delphi_MIXGEOV3S9{SFX}.json'
    if need(fcd, 'the calculation against DELPHI and ALEPH (\\TbCalcBelowTop*, \\TbAleph*)'):
        cd = jl(fcd); clo = np.asarray(cd['lo']); ct = clo >= 0.2 - 1e-9
        cs = np.asarray(cd['calc_over_delphi'])
        cvd = dict(calc_below_top=[100*float(np.min(1 - cs[ct])), 100*float(np.max(1 - cs[ct]))],
                   aleph_below_top=[100*float(np.min(1 - np.asarray(cd['aleph_over_delphi'])[ct])), 100*float(np.max(1 - np.asarray(cd['aleph_over_delphi'])[ct]))],
                   aleph_err_top=[100*float(np.min(np.asarray(cd['aleph_rel_err'])[ct])), 100*float(np.max(np.asarray(cd['aleph_rel_err'])[ct]))])
        tb['calc_vs_delphi'] = cvd
        for key, nm in (('calc_below_top', 'CalcBelowTop'), ('aleph_below_top', 'AlephBelowTop'), ('aleph_err_top', 'AlephErrTop')):
            textmacro(f'Tb{nm}Min', sig(cvd[key][0], 1 if cvd[key][0] < 9.5 else 2)); textmacro(f'Tb{nm}Max', sig(cvd[key][1], 1 if cvd[key][1] < 9.5 else 2))
        lo, hi3 = z3['lo'], z3['hi']; wd = hi3 - lo; w12 = (lo >= 0.05 - 1e-9) & (hi3 <= 0.30 + 1e-9); dat = z3['data']
        assert np.allclose(np.asarray(cd['lo']), lo[w12])
        fr = dict(delphi=float(np.sum((dat*wd)[w12])), calculation=float(np.sum(np.asarray(cd['calc_over_delphi'])*(dat*wd)[w12])))
        tb['fraction_005_030'] = fr
        textmacro('TbWinFracCalcApart', sig(abs(100*(1 - fr['calculation']/fr['delphi'])), 1))
    fcb_ = f'{G2}/calc_bins_nlo_point.json'
    if need(fcb_, 'the calculation in the bins of the data (\\TbCalcBelowEdge, \\CalcShift)'):
        cbj = jl(fcb_); cdl = cbj['delphi']; el, eh = np.asarray(cdl['lo']), np.asarray(cdl['hi'])
        assert np.allclose(np.asarray(cdl['y'])[np.isin(np.round(el, 6), np.round(z3['lo'], 6))], z3['data']), 'calc_bins holds other DELPHI values'
        k_ = np.where((el < cbj['window'][1]) & (eh > cbj['window'][1]))[0]; assert len(k_) == 1
        edge = dict(lo=float(el[k_[0]]), hi=float(eh[k_[0]]), calc_over_delphi=float(cdl['calc']['central'][k_[0]]/cdl['y'][k_[0]]))
        edge['below_percent'] = 100*(1 - edge['calc_over_delphi']); tb['calc_vs_delphi_edge_bin'] = edge
        textmacro('TbCalcBelowEdge', sig(edge['below_percent'], 1 if edge['below_percent'] < 9.5 else 2))
        pc = cbj.get('power_correction')
        if not pc:
            refuse(fcb_, "no power_correction (\\CalcShift)")
        else:
            numbers['calc_shift'] = pc; textmacro('CalcShift', sig(pc['shift']))
numbers['three_bands'] = tb

# ---- the envelope tests (make_numbers.py's block; G = 3 boxes, prior only) ------------------------------------
def _env(box):
    f = f'{ENV}/envelope_test_{ENV_TAG}_{box}{SFX}.json'
    return jload(f) if os.path.exists(f) else None
def _grp(d, g):
    lab = d['labels']
    if g == 'means':
        return lab[:7]
    return [l for l in lab if l.startswith({'thrust': 'thr_', 'nch': 'nch_'}[g])]
def _r(d, key, groups=('means', 'thrust', 'nch')):
    c = d['compare'][key]['ratio']
    return np.array([c[l] for g in groups for l in _grp(d, g) if c[l] is not None], float)
def _pct(x):
    return f'{100*x:.0f}'
BOXES = ['full', 'tune'] + [f'{k}_{g}' for k in ('tune', 'full') for g, _ in GENS]
EV = {b: _env(b) for b in BOXES}
need(f'{ENV}/envelope_test_{ENV_TAG}_full{SFX}.json', 'the full envelope box (\\Env*)')
for b in BOXES[1:]:
    need(f'{ENV}/envelope_test_{ENV_TAG}_{b}{SFX}.json', f'the envelope box {b} (\\Env*)')
for b in ['full'] + [f'full_{g}' for g, _ in GENS]:
    need(f'{ENV}/envelope_test_{ENV_TAG}_{b}{SFX}.npz', f'the draws of the envelope box {b} (\\Env*Shift, \\EnvFullCorr*)')
env = {}
if EV['full'] and EV['tune']:
    ef, et = EV['full'], EV['tune']
    textmacro('EnvNdraw', str(et['ndraw'])); textmacro('EnvNref', str(ef['nref']))
    def _bse(d):
        c = d['compare']['before/joint/lin_flat']; v = []
        for g in ('means', 'thrust', 'nch'):
            for l in _grp(d, g):
                if c['ratio'][l]:
                    v.append(c['ratio_se'][l]/c['ratio'][l])
        return min(v), max(v)
    for nm, d in (('Tune', et), ('Full', ef)):
        lo_, hi_ = _bse(d); textmacro(f'EnvBoot{nm}Min', _pct(lo_)); textmacro(f'EnvBoot{nm}Max', _pct(hi_)); env[f'boot_{nm}'] = [lo_, hi_]
    if f'before/draws{ef["ndraw"]}_vs_ref' in ef['compare']:
        rr = _r(ef, f'before/draws{ef["ndraw"]}_vs_ref'); textmacro('EnvNoiseSd', _pct(np.max(np.abs(rr - 1))))
        cn = max(ef['compare'][f'before/draws{ef["ndraw"]}_vs_ref'][f'corr_{g}']['max_abs_diff'] for g in ('thrust', 'nch'))
        textmacro('EnvNoiseCorr', f'{cn:.2f}')
    rt = _r(et, 'before/joint/lin_flat'); textmacro('EnvTuneSd', _pct(np.max(np.abs(rt - 1))))
    for g, nm in (('thrust', 'Thr'), ('nch', 'Nch')):
        textmacro(f'EnvTuneCorr{nm}', f"{et['compare']['before/joint/lin_flat'][f'corr_{g}']['max_abs_diff']:.2f}")
    rz = _r(et, 'before/joint/lin_z'); textmacro('EnvZMin', _pct(rz.min() - 1)); textmacro('EnvZMax', _pct(rz.max() - 1))
    textmacro('EnvLearnTune', _pct(np.max(np.abs(_r(et, 'before/omega/lin_flat') - 1))))
    textmacro('EnvLearnFull', _pct(np.max(np.abs(_r(ef, 'before/omega/lin_flat') - 1))))
    rb = _r(ef, 'before/joint/lin_flat', ('thrust', 'nch')); rm = _r(ef, 'before/joint/lin_flat', ('means',))
    textmacro('EnvFullBinMin', _pct(1 - rb.max())); textmacro('EnvFullBinMax', _pct(1 - rb.min()))
    textmacro('EnvFullMeanMin', _pct(1 - rm.max())); textmacro('EnvFullMeanMax', _pct(1 - rm.min()))
    textmacro('EnvThrBins', str(len(_r(ef, 'before/joint/lin_flat', ('thrust',)))))
    fz = f'{ENV}/envelope_test_{ENV_TAG}_full{SFX}.npz'
    if os.path.exists(fz):
        z = zload(fz); lab = [str(l) for l in z['labels']]; no = len(lab); Y = z['Y_joint'][:, :no]; yc = z['y_central'][:no]
        idx = {g: [lab.index(l) for l in _grp(ef, g)] for g in ('means', 'thrust', 'nch')}
        allx = sum(idx.values(), []); sh = np.abs(Y.mean(0) - yc)/Y.std(0, ddof=1)
        textmacro('EnvFullShift', f'{np.max(sh[allx]):.1f}')
        Ce = np.cov(Y, rowvar=False); Cl = z['C_lin_flat'][:no, :no] + z['C_learn'][:no, :no]
        cr = lambda A: A/np.sqrt(np.outer(np.diag(A), np.diag(A)))
        piv, els = [], []
        for g in ('thrust', 'nch'):
            ii = np.array(idx[g]); dd = np.abs(cr(Cl[np.ix_(ii, ii)]) - cr(Ce[np.ix_(ii, ii)]))
            p2 = np.argsort(Y.std(0, ddof=1)[ii]/np.abs(yc[ii]))[:2]
            iu = np.triu_indices(len(ii), 1); atp = np.isin(iu[0], p2) | np.isin(iu[1], p2)
            piv.append(dd[iu][atp].max()); els.append(dd[iu][~atp].max())
        textmacro('EnvFullCorrPivot', f'{max(piv):.1f}'); textmacro('EnvFullCorrElse', f'{max(els):.1f}')
    for g, nm in GENS:
        for b, n2 in ((f'tune_{g}', nm), (f'full_{g}', f'{nm}Full')):
            if EV[b]:
                textmacro(f'Env{n2}Sd', _pct(np.max(np.abs(_r(EV[b], 'before/joint/lin_flat') - 1))))
    for g, nm0 in GENS:
        b, nm = f'full_{g}', f'{nm0}Full'
        if not EV[b]:
            continue
        d_ = EV[b]; cb_ = d_['compare']['before/joint/lin_flat']
        rb_, rm_ = _r(d_, 'before/joint/lin_flat', ('thrust', 'nch')), _r(d_, 'before/joint/lin_flat', ('means',))
        textmacro(f'Env{nm}BinMin', _pct(1 - rb_.max())); textmacro(f'Env{nm}BinMax', _pct(1 - rb_.min()))
        textmacro(f'Env{nm}MeanMin', _pct(1 - rm_.max())); textmacro(f'Env{nm}MeanMax', _pct(1 - rm_.min()))
        cm_ = max(cb_[f'corr_{gg}']['max_abs_diff'] for gg in ('thrust', 'nch')); textmacro(f'Env{nm}Corr', f'{cm_:.2f}')
        env[b] = dict(bins_narrower=[1 - rb_.max(), 1 - rb_.min()], means_narrower=[1 - rm_.max(), 1 - rm_.min()],
                      corr_max_abs_diff=cm_, bins_wider=int(np.sum(rb_ > 1)), n_bins=int(len(rb_)))
        fzb = f'{ENV}/envelope_test_{ENV_TAG}_{b}{SFX}.npz'
        if os.path.exists(fzb):
            zb_ = zload(fzb); lab_ = [str(l) for l in zb_['labels']]; no_ = len(lab_)
            Yb_, ycb_ = zb_['Y_joint'][:, :no_], zb_['y_central'][:no_]
            ix_ = [lab_.index(l) for gg in ('means', 'thrust', 'nch') for l in _grp(d_, gg)]
            shb_ = float(np.max((np.abs(Yb_.mean(0) - ycb_)/Yb_.std(0, ddof=1))[ix_])); env[b]['shift_max'] = shb_
            textmacro(f'Env{nm}Shift', f'{shb_:.1f}')
    cbt_ = et['compare']['before/joint/lin_flat']
    textmacro('EnvTuneCorr', f"{max(cbt_[f'corr_{g}']['max_abs_diff'] for g in ('thrust', 'nch')):.2f}")
    parts_ = [('FullBin', rb), ('FullMean', rm)]
    parts_ += [(f'{nm}FullBin', _r(EV[f'full_{g}'], 'before/joint/lin_flat', ('thrust', 'nch'))) for g, nm in GENS if EV[f'full_{g}']]
    env['unsigned'] = {}
    for nm, r_ in parts_:
        wd_, nw_ = max(float(np.max(r_ - 1)), 0.0), max(float(np.max(1 - r_)), 0.0)
        textmacro(f'Env{nm}Wider', _pct(wd_)); textmacro(f'Env{nm}Narrower', _pct(nw_)); textmacro(f'Env{nm}WiderN', str(int(np.sum(r_ > 1))))
        env['unsigned'][nm] = dict(wider=wd_, narrower=nw_, n_wider=int(np.sum(r_ > 1)), n=int(len(r_)))
numbers['envelope'] = env

# ---- the Pythia box (the ranges of the third generator, P_meta.json) -------------------------------------------
if PMETA and need(PMETA, 'the Pythia design (\\PythiaBox*)'):
    pm = jl(PMETA); box = pm.get('p_box') or pm.get('box'); ax = pm.get('p_axes') or pm.get('axes')
    numbers['pythia_box'] = dict(zip(ax, box))
    for a, (l_, h_) in zip(ax, box):
        nm = ''.join(w.capitalize() for w in re.split(r'[_\W]+', a) if w)
        textmacro(f'PythiaBox{nm}Lo', f'{l_:g}'); textmacro(f'PythiaBox{nm}Hi', f'{h_:g}')

# ---- the Rate macros of the rate-and-shape results ------------------------------------------------------------
fr_ = f'{D}/rate_numbers.tex'
if need(fr_, 'the rate-and-shape macros (rate_shape_outputs_g.py)'):
    READ.add(fr_)
    for line in open(fr_):
        if line.startswith('\\newcommand'):
            macros.append(line.rstrip('\n'))

# ---- the review numbers of the chapter (review_numbers.tex) ----------------------------------------------------
# generator-dependent, recomputed at G = 3 (app/review_g.py): MomResid<G>Before, MomResidAfter, MomSetChangeMax;
# the calculation alone (CalcRefit*, CalcBmass*) and each generator alone at its default tune in the lowest bin
# (LowBin*, Pythia included) do not depend on the mixture and are copied from the published review_numbers.tex
REV_COPY = ('CalcRefitAlphas', 'CalcRefitAlphaZero', 'CalcBmassMin', 'CalcBmassMax', 'LowBinSherpa', 'LowBinHerwig',
            'LowBinSherpaRivet', 'LowBinHerwigRivet', 'LowBinPythia')
frv = f'{D}/review_{THREE_TAG}.tex'
if need(frv, 'the moment pulls and the moment-set check at G = 3 (review_g.py)'):
    READ.add(frv)
    macros.extend(l.rstrip('\n') for l in open(frv) if l.startswith('\\newcommand'))
fpub = os.environ.get('REVIEW_TEX', os.path.join(OUTD, 'review_numbers_published.tex'))
if need(fpub, 'the published review_numbers.tex (CalcRefit*, CalcBmass*, LowBin*)'):
    READ.add(fpub); pub = {}
    for l in open(fpub):
        m = re.match(r'\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$', l)
        if m:
            pub[m.group(1)] = m.group(2)
    for k in REV_COPY:
        if k in pub:
            textmacro(k, pub[k])
    numbers['review_copied'] = {k: pub.get(k) for k in REV_COPY}

# ---- closure of the three-generator mixture (opening of Sec. propagate; app/g3_closure.py) ---------------------
# In Table 1's conventions (make_numbers.py): strict test on the fresh-only held-out events, T = 1, every width divided
# by B, mean and sample sd over the three trainings, uniform weights the mean over observables. g3_closure.py runs the
# same code on the two-generator mixture first; that check must give numbers.tex's AccDenseMixFacStrict = 1.096.
fcl = os.environ.get('G3_CLOSURE', f'{ENV}/inputs/g3_closure.json')
if need(fcl, 'the closure of the three-generator mixture (app/g3_closure.py)'):
    cl = jl(fcl); g3 = cl['g3']; numbers['closure_g3'] = g3
    if f"{cl['g2_check']['master']:.3f}" != '1.096':
        refuse(fcl, f"its two-generator check gives {cl['g2_check']['master']:.4f}, not AccDenseMixFacStrict = 1.096")
    textmacro('AccThreeMixFacStrict', f"{g3['master']:.3f}")
    textmacro('AccThreeMixFacStrictSd', f"{g3['master_sd']:.3f}")
    textmacro('AccThreeMixUniStrict', f"{g3['uniform']:.1f}")
    for g in ('Sherpa', 'Herwig', 'Pythia'):
        textmacro(f'ThreeMix{g}PointsStrict', f"{g3['per_gen'][g]:.2f}")
    textmacro('ThreeMixSherpaHerwigPointsStrict', f"{g3['sherpa_herwig']:.3f}")

# ---- the learning band against the held-out runs (opening of Sec. propagate; app/wifi_coverage_g3.py) -----------
# Sec. 3.5's test (make_numbers.py's \Cov*) for the three trainings of the three-generator mixture, on all 320,000
# fresh events of each of the 72 held-out points: the rms over the points of the pulls of the five means without and
# with the learning band, and of their relative errors, each range over the five observables and three trainings;
# per generator the largest rms with the band. The text says that only one rms per generator and observable exceeds
# one, Pythia's charged multiplicity in one training; that is checked. wifi_coverage_MIX17.json, the same code on the
# released two-generator inputs, must give the published wifi_coverage_MIXGEOV3S9.json.
COV3 = os.environ.get('COVERAGE_TAGS_G3', ' '.join(f'{THREE_TAG[:-1]}{k}' for k in range(3))).split()
fcv = [f'{ENV}/inputs/wifi_coverage_{t}.json' for t in COV3]
fck = f'{ENV}/inputs/wifi_coverage_MIX17.json'
if all([need(f, 'the learning-band coverage of the three-generator mixture (app/wifi_coverage_g3.py)') for f in fcv]) \
        and need(fck, 'its two-generator check (app/wifi_coverage_g3.py on MIX17)'):
    ck = jl(fck)['check']
    if ck['max_rel_diff']['z_with'] > 1e-3 or ck['max_rel_diff']['pred'] > 1e-6:
        refuse(fck, f"its two-generator check differs from the published coverage: {ck['max_rel_diff']}")
    CV = [jl(f) for f in fcv]
    vals = lambda key: [v[key] for d in CV for v in d['summary'].values()]
    above = sorted((g, o, k) for k, d in enumerate(CV) for g, s in d['per_generator'].items() for o, v in s.items()
                   if v['rms_z_with'] > 1)
    cov = dict(tags=COV3, n_points=[d['n_points'] for d in CV],
               z_without=[min(vals('rms_z_without')), max(vals('rms_z_without'))],
               z_with=[min(vals('rms_z_with')), max(vals('rms_z_with'))],
               rel_error_percent=[100*min(vals('rms_rel_error')), 100*max(vals('rms_rel_error'))],
               per_generator_z_with_max={g: max(v['rms_z_with'] for d in CV for v in d['per_generator'][g].values())
                                         for g in CV[0]['per_generator']},
               beyond_two_with={g: sum(abs(p[o]['z_with']) > 2 for d in CV for p in d['points'] if p['generator'] == g
                                       for o in d['summary']) for g in CV[0]['per_generator']},
               rms_above_one=above, two_generator_check=ck['max_rel_diff'])
    # Sec. learncheck and Fig. coverage, per generator: the rms of all its pulls with the band (five observables, three
    # trainings, 24 points each, as the figure's panels), and the largest single pull of the training and observable
    # whose rms exceeds one. The text spells out the counts beyond two standard deviations; they are checked.
    zg = {g: [p[o]['z_with'] for d in CV for p in d['points'] if p['generator'] == g for o in d['summary']]
          for g in CV[0]['per_generator']}
    cov['rms_z_with_by_generator'] = {g: float(np.sqrt(np.mean(np.square(z)))) for g, z in zg.items()}
    (_, o_hi, k_hi), = above
    cov['pythia_worst_pull'] = max((abs(p[o_hi]['z_with']), p['rid']) for p in CV[k_hi]['points'] if p['generator'] == 'pythia')
    numbers['coverage_g3'] = cov
    if [(g, o) for g, o, _ in above] != [('pythia', 'nch')]:
        refuse(fcv[0], f'the text says only Pythia\'s charged multiplicity in one training has an rms above one: {above}')
    if cov['beyond_two_with'] != dict(sherpa=1, herwig=9, pythia=7):
        refuse(fcv[0], f"the text says 17 pulls beyond two: 1 Sherpa, 9 Herwig, 7 Pythia: {cov['beyond_two_with']}")
    textmacro('CovThreeZWithoutMin', f"{cov['z_without'][0]:.1f}"); textmacro('CovThreeZWithoutMax', f"{cov['z_without'][1]:.1f}")
    textmacro('CovThreeZWithMin', f"{cov['z_with'][0]:.2f}"); textmacro('CovThreeZWithMax', f"{cov['z_with'][1]:.2f}")
    textmacro('CovThreeErrMin', f"{cov['rel_error_percent'][0]:.1f}"); textmacro('CovThreeErrMax', f"{cov['rel_error_percent'][1]:.1f}")
    textmacro('CovThreePythiaZWithMax', f"{cov['per_generator_z_with_max']['pythia']:.2f}")
    for g, z in cov['rms_z_with_by_generator'].items():
        textmacro(f'CovThree{g.capitalize()}RmsWith', f'{z:.2f}')
    textmacro('CovThreePythiaWorstPull', f"{cov['pythia_worst_pull'][0]:.1f}")

# ---- Sec. 3 and the appendices at three generators (2026-12-10) -----------------------------------------------
# The paper has no two-generator mixture any more: every mixture number of Sec. 3 and of the appendices is the
# three-generator mixture's, and Stage P (Pythia alone) joins Stages D and E. The numbers come from the four parts of
# lmx_runs/g3sec3 on Symmetry (misc: tables, responses, truncation, selection, reference passes; indep: the
# independent points; dctr: conventional DCTR, late fusion and the cost; nconv3: the learning-band studies), each a
# results.json of macro -> {value, source}, copied to ENV_DIR/inputs/g3sec3/<part>/results.json. Where the quantity
# is the one of make_numbers.py or review_numbers.tex, the name is the same and numbers_g3.tex redefines it; Stage P
# and the mixture rows have new names. A value this script already wrote must agree.
S3 = os.environ.get('G3SEC3_DIR', f'{ENV}/inputs/g3sec3')
# indepall (Dec 23) replaces indep: every independent-point number in Table 2's convention (runs k1..k4, 1.6e5 report
# events), the independent column of Table 2, the counts of Table 1, and Sec. 3.4's Indep*; indep/results.json stays as
# the record of the earlier convention (all five runs, 2e5 report events).
S3_PARTS = os.environ.get('G3SEC3_PARTS', 'misc indepall dctr nconv3').split()
S3_RENAME = dict(AccPFacStrict='AccDensePythiaFacStrict', AccPFacStrictSd='AccDensePythiaFacStrictSd',
                 AccPUniStrict='AccDensePythiaUniStrict', AccPCatStrict='AccDensePythiaCatStrict',
                 AccPCatStrictSd='AccDensePythiaCatStrictSd', AccMixCatStrict='AccThreeMixCatStrict',
                 AccMixCatStrictSd='AccThreeMixCatStrictSd', AccMixFacStrict='AccThreeMixFacStrict',
                 AccMixFacStrictSd='AccThreeMixFacStrictSd')
S3_GIVEN = {}
for part in S3_PARTS:
    f = f'{S3}/{part}/results.json'
    if not need(f, f'the three-generator numbers of Sec. 3 and the appendices, part {part} (lmx_runs/g3sec3/{part})'):
        continue
    for name, m in jl(f)['macros'].items():
        name = S3_RENAME.get(name, name)
        if name in S3_GIVEN and S3_GIVEN[name][0] != str(m['value']):
            refuse(f, f'\\{name} = {m["value"]} here but {S3_GIVEN[name][0]} in part {S3_GIVEN[name][1]}')
        S3_GIVEN.setdefault(name, (str(m['value']), part))
have = {re.match(r'\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$', m, re.S).group(1):
        re.match(r'\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$', m, re.S).group(2) for m in macros}
for name, (value, part) in S3_GIVEN.items():
    if name in have:
        if have[name] != value:
            refuse(f'{S3}/{part}/results.json', f'\\{name} = {value}, but this script computes {have[name]}')
        continue
    textmacro(name, value)
numbers['g3sec3'] = {name: dict(value=v, part=p) for name, (v, p) in S3_GIVEN.items()}
# Sec. ladder quotes the baryon-count widths of the larger models as the range Stage P to the mixture: the published
# Stages D and E (G2_NUMBERS, the paper's numbers.tex, copied to ENV_DIR/inputs/numbers_published.tex) must lie
# inside it.
fg2 = os.environ.get('G2_NUMBERS', f'{ENV}/inputs/numbers_published.tex')
if need(fg2, "the paper's numbers.tex (Stages D and E)") and {'ObsDensePythiaNbStrict', 'ObsThreeMixNbStrict'} <= set(S3_GIVEN):
    READ.add(fg2)
    g2tex = dict(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}', open(fg2).read()))
    lo, hi = float(S3_GIVEN['ObsDensePythiaNbStrict'][0]), float(S3_GIVEN['ObsThreeMixNbStrict'][0])
    de = [float(g2tex[k]) for k in ('ObsDenseSherpaNbStrict', 'ObsDenseHerwigNbStrict')]
    if not all(lo <= v <= hi for v in de):
        refuse(fg2, f'the baryon range {lo}-{hi} (Stage P to the mixture) must hold Stages D and E: {de}')

# ---- the map of Stage C (Fig. 3) in Table 2's convention (g3sec3/indepall, Dec 23) ----------------------------
# make_numbers.py's block on the average over Table 2's three Stage C networks of eval_valid.py at the twelve
# independent points (runs k1..k4) and the five held-out points (the strict set), 1.6e5 report events, T = 1, divided
# by B (indepall/scripts/post_map.py); \XpNullMean from xp_null.py on the strict held-out runs. numbers_g3.tex
# redefines these names of numbers.tex.
fmap = f'{S3}/indepall/valid_map_C_f320.json'
if need(fmap, 'the map of Stage C in Table 2\'s convention (\\Map*)'):
    vm = jl(fmap)
    pts = [r for k, r in vm.items() if k not in ('summary', 'provenance') and r.get('kind') == 'valid']
    NONB = ['1_minus_thrust', 'B_total', 'rho_heavy', 'mult_total', 'x_p', 'strange', 'joint_thrust_mult']
    means = {o: float(np.mean([r[o] for r in pts])) for o in NONB + ['nbaryon']}
    per_run_nonb = [r[o] for r in pts for o in NONB]
    nb = [r['nbaryon'] for r in pts]
    BOX = [(0.120, 0.008), (0.475, 0.175), (1.30, 0.50)]
    dist = [max(abs((r['theta'][i] - BOX[i][0])/BOX[i][1]) for i in range(3)) for r in pts]
    z = [r['nbaryon_absz'] for r in pts]      # mean over the three networks of |z|, averaged as the widths are
    order = np.argsort(dist)
    mp = dict(file=fmap, n=len(pts), mean_per_obs=means,
              nonbaryon_mean_range=[min(means[o] for o in NONB), max(means[o] for o in NONB)],
              nonbaryon_run_range=[min(per_run_nonb), max(per_run_nonb)],
              baryon_run_range=[min(nb), max(nb)], baryon_mean=means['nbaryon'],
              baryon_z_near=float(np.mean([z[i] for i in order[:5]])), baryon_z_far=float(np.mean([z[i] for i in order[5:]])),
              baryon_z_over_two=int(sum(v > 2 for v in z)))
    if mp['n'] != 12:
        refuse(fmap, f'{mp["n"]} independent points, not 12')
    numbers['map'] = mp
    for name, v, d in (('MapNonbMeanMin', mp['nonbaryon_mean_range'][0], 2), ('MapNonbMeanMax', mp['nonbaryon_mean_range'][1], 2),
                       ('MapNonbRunMin', mp['nonbaryon_run_range'][0], 1), ('MapNonbRunMax', mp['nonbaryon_run_range'][1], 1),
                       ('MapBaryonRunMin', mp['baryon_run_range'][0], 1), ('MapBaryonRunMax', mp['baryon_run_range'][1], 1),
                       ('MapBaryonMean', mp['baryon_mean'], 2), ('MapBaryonZNear', mp['baryon_z_near'], 1),
                       ('MapBaryonZFar', mp['baryon_z_far'], 1)):
        textmacro(name, f'{v:.{d}f}')
    textmacro('MapBaryonZOverTwo', str(mp['baryon_z_over_two']))
fxp = f'{S3}/indepall/xp_null_f320.json'
if need(fxp, 'the x_p spectrum between two halves of one strict held-out run (\\XpNullMean)'):
    xp = jl(fxp); numbers['xp_null'] = xp
    textmacro('XpNullMean', f"{xp['mean']:.2f}")

# ---- every macro of the chapter must be written ---------------------------------------------------------------
# the macros the chapter uses (Sec. 5, Apps. B and C of main.tex on GitHub, 2026-12-02), plus the Pythia ones
EXPECTED = set("""
CalcAlphaZero CalcAlphas CalcShift EnvBootFullMax EnvBootTuneMax EnvFullBinNarrower EnvFullBinWider EnvFullCorrElse
EnvFullCorrPivot EnvFullMeanNarrower EnvFullMeanWider EnvFullShift EnvHerwigSd EnvLearnFull EnvLearnTune EnvNdraw
EnvNoiseCorr EnvNoiseSd EnvNref EnvSherpaSd EnvTuneCorr EnvTuneSd EnvZMax EnvZMin TbAlephBelowTopMax TbAlephBelowTopMin
TbAlephErrTopMax TbAlephErrTopMin TbCalcBelowEdge TbCalcBelowTopMax TbCalcBelowTopMin TbNodes TbWinFracCalcApart
RateBinGenBeforeMax RateBinGenBeforeMin RateBinGenMax RateBinGenMin RateBinTheoryDownMax RateBinTheoryDownMin
RateBinTheoryUpMax RateBinTheoryUpMin RateFractionExcess RateGenDiffAfter RateGenDiffBefore RateHerwigBeforeDevMax
RateLastInternalDeficit RateLastInternalPull RateMaxWeightHerwig RateMaxWeightMid RateMaxWeightSherpa
RateMixAfterExcessMax RateNbShift RateNch RateNchBefore RateNchDataPull RateNchGen RateNchGenAfter RateNchGenBefore
RatePeakRatio RatePeakRatioBefore RateSherpaBeforeDevMax RateStatMeansMax RateTheoryRateDown RateTheoryRateUp
RateTheoryShareMin RateThrust RateThrustDown RateThrustUp RateWindowFraction
CalcBmassMax CalcBmassMin CalcRefitAlphaZero CalcRefitAlphas LowBinHerwig LowBinHerwigRivet LowBinPythia LowBinSherpa
LowBinSherpaRivet MomResidAfter MomResidHerwigBefore MomResidSherpaBefore MomSetChangeMax
EnvPythiaSd EnvPythiaFullSd RateMaxWeightPythia RatePythiaBeforeDevMax MomResidPythiaBefore
AccThreeMixFacStrict AccThreeMixFacStrictSd AccThreeMixUniStrict ThreeMixPythiaPointsStrict ThreeMixSherpaHerwigPointsStrict
CovThreeZWithoutMin CovThreeZWithoutMax CovThreeZWithMin CovThreeZWithMax CovThreeErrMin CovThreeErrMax CovThreePythiaZWithMax
CovThreeSherpaRmsWith CovThreeHerwigRmsWith CovThreePythiaRmsWith CovThreePythiaWorstPull
AccDensePythiaFacStrict AccDensePythiaFacStrictSd AccDensePythiaUniStrict ObsDensePythiaThrustStrict
ObsDensePythiaMultStrict ObsDensePythiaBtotStrict ObsDensePythiaRhoHStrict ObsDensePythiaNbStrict
ObsDensePythiaStrangeStrict ObsThreeMixThrustStrict ObsThreeMixMultStrict ObsThreeMixBtotStrict ObsThreeMixRhoHStrict
ObsThreeMixNbStrict ObsThreeMixStrangeStrict BaryonShiftErrors HerwigShowerShiftRatio WidthBinPercent
WidthMeanPercentMin WidthMeanPercentMax TruncMaxPercent RefPassesThreeMix RefPassesWide AccFinalFacStrictMin
AccFinalFacStrictMax AccFinalUniStrictMin AccFinalUniStrictMax
IndepMixFac IndepHeldMixFac IndepSpreadMixFac IndepInnerMixFac IndepUniNew IndepUniInner IndepNewPythia IndepHeldPythia
WifiLossMeanOne WifiLossMeanTwo WifiLossMeanThree WifiLossFitOne WifiLossFitTwo WifiLossFitThree WifiWidthMeanOne
WifiWidthMeanTwo WifiWidthMeanThree WifiWidthFitOne WifiWidthFitTwo WifiWidthFitThree WifiOwnGenMin WifiOwnGenMax
WifiOutlierLogRatio BandThrustOne BandThrustFour BandThrustBigMin BandThrustBigMax LearnErrThrust
CovFreshFourSherpa CovFreshFourHerwig CovFreshFourPythia CovFreshEightSherpa CovFreshEightHerwig CovFreshEightPythia
CostFacCpu CostOneTimeCpu CostOneTimeGpu CostRestCpu CostSpeedupCpu CostSpeedupGpu CostStopFac CostStopSep CostTrainStep
CostVarCatDays CostVarFacSec CostWCatCpuMin CostWCatGpu CostWFacCpu
AccDensePythiaCatStrict AccDensePythiaCatStrictSd AccThreeMixCatStrict AccThreeMixCatStrictSd AccDensePythiaCatRefStrict AccMixLateStrict BandThrustEight
CovEightZWithMin CovEightZWithMax CovEightZWithoutMin CovEightZWithoutMax
IndepSpreadMixFacSH IndepNewSherpa IndepHeldSherpa IndepNewHerwig IndepHeldHerwig
AccAugAFacIndep AccAugAFacIndepSd AccAugAUniIndep AccAugBFacIndep AccAugBFacIndepSd AccAugBUniIndep AccAugCFacIndep
AccAugCFacIndepSd AccAugCUniIndep AccDenseSherpaFacIndep AccDenseSherpaFacIndepSd AccDenseSherpaUniIndep
AccDenseHerwigFacIndep AccDenseHerwigFacIndepSd AccDenseHerwigUniIndep AccDensePythiaFacIndep AccDensePythiaFacIndepSd
AccDensePythiaUniIndep AccThreeMixFacIndep AccThreeMixFacIndepSd AccThreeMixUniIndep
IndepPointsA IndepPointsB IndepPointsC IndepPointsD IndepPointsE IndepPointsP IndepPointsMix
MapNonbMeanMin MapNonbMeanMax MapNonbRunMin MapNonbRunMax MapBaryonRunMin MapBaryonRunMax MapBaryonMean MapBaryonZNear
MapBaryonZFar MapBaryonZOverTwo XpNullMean
""".split())
written = {re.match(r'\\newcommand\{\\([A-Za-z]+)\}', m).group(1) for m in macros}
missing = sorted(EXPECTED - written)
if missing:
    refuse(os.path.join(OUTD, 'numbers_g3.tex'), 'macros of the chapter not written: ' + ' '.join('\\' + m for m in missing))
dups = sorted({m for m in written if sum(1 for x in macros if x.startswith(f'\\newcommand{{\\{m}}}')) > 1})
if dups:
    refuse(os.path.join(OUTD, 'numbers_g3.tex'), 'macros written twice: ' + ' '.join(dups))
numbers['inputs'] = sorted(os.path.realpath(p) for p in READ)
head = '% written by phase2tools/make_numbers_g3.py (the final chapter at three generators), do not edit\n'
if REFUSED:
    why = '\n'.join(f'  {f}: {w}' for f, w in REFUSED)
    if not NUMBERS_TEST:
        sys.exit(f'make_numbers_g3.py: not the inputs of the full run, nothing written:\n{why}')
    print(f'NUMBERS_TEST=1: macros of inputs the full run refuses, for tests only:\n{why}')
    numbers['test_only_refused_inputs'] = [dict(file=f, reason=w) for f, w in REFUSED]
    head += '% TEST ONLY (NUMBERS_TEST=1): made from inputs the full run refuses, see numbers_g3.json\n'
os.makedirs(OUTD, exist_ok=True)
json.dump(numbers, open(os.path.join(OUTD, 'numbers_g3.json'), 'w'), indent=1)
open(os.path.join(OUTD, 'numbers_g3.tex'), 'w').write(head + '\n'.join(macros) + '\n')
print(f'{len(macros)} macros -> {os.path.join(OUTD, "numbers_g3.tex")}')
