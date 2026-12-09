#!/usr/bin/env python3
"""The sanity checks of the G = 3 chain for TAG (lmx_pythia, app/): writes output/<TAG>/check_g3.json.
  nodes     the 2000 rate-and-shape nodes are the full envelope box's draws (largest |difference|)
  central   the mixture at the centre of the simplex is the average of the generators: the rate-and-shape central
            prediction (after and before) against the mean of the per-generator ones, and the envelope full box's
            y_central (every generator at its box centre) against the mean of y_central_<g>
  xi        the second moments of the prior used (5/27, 2/27; total concentration two) and the shares 1/3
    python check_g3.py G3S9s0 [OTAG]
"""
import json, sys
import numpy as np

TAG = sys.argv[1]; O = f"output/{sys.argv[2] if len(sys.argv) > 2 else TAG}"   # [OTAG]: the output folder (chain_*.sbatch OTAG)
z = np.load(f'{O}/rate_shape/rate_shape.npz'); e = np.load(f'{O}/envelope_test_{TAG}_full_lin.npz')
gs = [str(g) for g in z['gens']]; G = len(gs)
rel = lambda a, b: float(np.max(np.abs(a - b))/np.max(np.abs(b)))
out = dict(tag=TAG, generators=gs)
# the nodes are the full box's 2000 draws (seed 11); an envelope with more draws (chain_env NDRAW) is another design
out['nodes_vs_envelope_full_TH'] = (float(np.max(np.abs(z['nodes'] - e['TH']))) if e['TH'].shape == z['nodes'].shape
                                   else f'n/a: envelope has {len(e["TH"])} draws, the nodes {len(z["nodes"])}')
for side in ('after', 'before'):
    out[f'central_{side}_vs_mean_of_generators'] = rel(z[side], np.mean([z[f'{g}_{side}'] for g in gs], 0))
short = dict(sherpa='S', herwig='H', pythia='P')
out['envelope_full_centre_vs_mean_of_generators'] = rel(e['y_central'], np.mean([e[f'y_central_{short[g]}'] for g in gs], 0))
out['xi_E'] = np.asarray(z['xi_E']).tolist(); out['xi_mean'] = np.asarray(z['xi_mean']).tolist()
assert np.allclose(z['xi_E'], (2*np.full((G, G), 1/G**2) + np.eye(G)/G)/3)
out['theta_shares'] = z['theta'][-(G - 1):].tolist()
json.dump(out, open(f'{O}/check_g3.json', 'w'), indent=1)
for k, v in out.items():
    print(f'{k:48s} {v}')
