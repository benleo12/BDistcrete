"""Common pieces of the Sec. 5 checks: the paper's own modules (pythia/app, read only), inputs and central point."""
import os, sys
import numpy as np
R = '/mnt/beegfs/bassi/reweighting'; A = R + '/lmx_runs/pythia/app'; HERE = R + '/lmx_runs/sec5_checks'
sys.path.insert(0, A)
import g3lib as L
from gentune import mixture, bands, maxent
from gentune.maxent import load_targets, Targets
EXPORT = R + '/lmx_runs/pythia/run/output/models/MIXG3X9s0_cond.npz'
REF = A + '/inputs/reference_G3X9s0.npz'
TARGETS = A + '/inputs/targets_thrust_rate_shape.npz'
FACTORS = A + '/inputs/factors_g3.json'
STORED = A + '/output/G3X9s0N6000/rate_shape/rate_shape.npz'
CEN = np.array([float(v) for v in "0.118,0.68,3.9,0.48,0.46,0.17,0.97,0.18,0.102337,0.654714,3.528693,1.849375,0.914156,0.374094,0.33107,0.78,0.1365,0.5,0.68,0.98,0.335,0.217,0.081,0.5,0.3333333333333333,0.3333333333333333".split(',')])
PAR = ['S:ALPHAS', 'S:PT_MAX', 'S:ALPHA_L', 'S:GAMMA_L', 'S:STRANGE', 'S:BARYON', 'S:ALPHA_G', 'S:BETA_L',
       'H:AlphaIn', 'H:pTmin', 'H:ClMax', 'H:ClPow', 'H:PSplit', 'H:PwtS', 'H:PwtDI', 'H:ClSmr',
       'P:alphaS', 'P:pTmin', 'P:aLund', 'P:bLund', 'P:sigma', 'P:StoUD', 'P:QQtoQ', 'P:mesonV']
H = slice(7, 27)


def setup(targets=TARGETS):
    mix = L.Mixture(EXPORT); calc = load_targets(targets)
    ref = L.Reference(REF, EXPORT, mix.heads[mix.gens[0]], calc)
    return mix, ref, calc


def impose1(lw0, inwin, F, calc, which='central'):
    """The calculation imposed on one generator's log weights (what gentune.mixture.impose does per generator)."""
    lw, lam, info = calc.impose(lw0, inwin, F, which=which)
    assert info['converged']
    return np.exp(lw), info
