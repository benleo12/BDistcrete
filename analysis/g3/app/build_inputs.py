#!/usr/bin/env python3
"""The reference bundle of a three-generator export for the application (lmx_pythia, app/), and the replay checks.

    cd lmx_runs/pythia/run && python ../app/build_inputs.py G3S9s0      (reads output/models/MIX<TAG>_{cond,ref,trunk})

app/inputs/reference_<TAG>.npz: the per-event observables of the export's own reference bundle MIX<TAG>_ref.npz
(1_minus_thrust, B_total, rho_heavy, mult_total, nbaryon, strange, written photon-free by the training under
BEAM_PHOTONS=remove) and nch, the number of charged particles among the stored particles (charge column 5 != 0 and
inside the mask), the rule of directlib.Model and of the released reference_MIX17.npz. The event vectors AE stay in
the export (g3lib.Reference reads them there).

app/inputs/replay_<TAG>.json:
  checksum  the export's f_checksum (the training's own numpy replay at f_checksum_theta, first 256 reference events)
            against g3lib's head of the generator at that corner
  corners   per generator and member, the trained torch parameter network (trunk.pt, r2_ladder.Geo3MixturePFN.f_from_a
            on the export's a(Phi)) against g3lib's replay of the exported arrays, on the first 4096 reference events
            at the box centre and at two random points of that generator's box, each at the generator's corner
"""
import json, os, sys, time
import numpy as np

TAG = sys.argv[1]
APP = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, APP)
M = f'output/models/MIX{TAG}'
c = np.load(f'{M}_cond.npz')
os.environ['LADDER_HEAD_KIND'] = str(c['head_kind'])
os.environ.setdefault('LADDER_ACT', str(c['act'])); os.environ.setdefault('LADDER_EMB_SCALE', str(c['emb_scale']))
os.environ.setdefault('LADDER_K', str(int(c['K_bilinear'])))
os.environ['LADDER_MIX_SPLIT3'] = f"{c['B0_W0'].shape[1]},{c['BH0_W0'].shape[1]},{c['BP0_W0'].shape[1]}"
os.environ['LADDER_MIX_SPLIT'] = f"{c['B0_W0'].shape[1]},{c['BH0_W0'].shape[1]}"
import g3lib as L
t0 = time.time(); os.makedirs(f'{APP}/inputs', exist_ok=True)
out = f'{APP}/inputs/reference_{TAG}.npz'
r = np.load(f'{M}_ref.npz')
N = int(c['AE'].shape[1]); P, Mk = r['particles'], r['mask'].astype(bool)
assert P.shape[0] == N == len(r['1_minus_thrust']), (P.shape, N)
nch = ((P[..., 5] != 0) & Mk).sum(1).astype(np.int16)
keys = ('1_minus_thrust', 'B_total', 'rho_heavy', 'mult_total', 'nbaryon', 'strange')
np.savez(out, nch=nch, **{k: r[k] for k in keys}, source=np.array(os.path.realpath(f'{M}_ref.npz')),
         export=np.array(os.path.realpath(f'{M}_cond.npz')), beam_photons=np.array('remove'))
print(f'{out}: {N} events, <nch> = {nch.mean():.4f} [{time.time()-t0:.0f} s]', flush=True)
del P, Mk, r
mix = L.Mixture(f'{M}_cond.npz'); rep = dict(tag=TAG, generators=list(mix.gens), n_events=N)
# the export's own replay
th = np.asarray(c['f_checksum_theta'], np.float64); x = mix.xi(th); g = mix.gens[int(np.argmax(x))]
assert x.max() == 1.0
A = mix.heads[g].pack(np.asarray(c['AE'][:, :256]), np.float64)
f = mix.heads[g].logit(A, mix.part(th, g), False)
rep['checksum'] = dict(generator=g, theta=th.tolist(), max_abs_diff=float(np.abs(f - c['f_checksum']).max()),
                       max_abs=float(np.abs(c['f_checksum']).max()))
print('checksum', rep['checksum'], flush=True)
# the trained torch networks against the exported arrays, at each generator's corner
import torch
sys.path.insert(0, os.getcwd())                 # run/: its r2_ladder.py (geometric3)
import r2_ladder as R
t = torch.load(f'{M}_trunk.pt', map_location='cpu', weights_only=False)
models = []
for mi, st in enumerate(t['models']):
    mm = R.make_model(len(t['feat_mu']), mix.nt, int(c['K_bilinear'])); mm.load_state_dict(st); mm.eval(); models.append(mm)
n = 4096; AE = np.asarray(c['AE'][:, :n], np.float64); rng = np.random.default_rng(7); rep['corners'] = {}
for g in mix.gens:
    hd = mix.heads[g]; lo, hi = hd.box[:, 0], hd.box[:, 1]
    pts = [hd.centre] + [lo + (hi - lo)*rng.random(hd.nt) for _ in range(2)]
    worst = 0.0; scale = 0.0
    for pt in pts:
        theta = mix.norm[:, 0].copy(); theta[mix.own[g]] = pt; theta[mix.fr] = mix.corner[g]
        tn = (theta - mix.norm[:, 0])/mix.norm[:, 1]
        for mi, mm in enumerate(models):
            with torch.no_grad():
                ft = mm.f_from_a(torch.tensor(AE[mi], dtype=torch.float32),
                                 torch.tensor(tn, dtype=torch.float32).expand(n, mix.nt)).double().numpy()
            fn = AE[mi] @ hd._bvec(mi, hd.tn(pt))
            worst = max(worst, float(np.abs(ft - fn).max())); scale = max(scale, float(np.abs(fn).max()))
    rep['corners'][g] = dict(points=[p.tolist() for p in pts], members=len(models), events=n,
                             max_abs_diff=worst, max_abs_logit=scale)
    print(f'corner {g}: torch vs exported arrays max |diff| {worst:.2e} (largest |logit| {scale:.2f})', flush=True)
json.dump(rep, open(f'{APP}/inputs/replay_{TAG}.json', 'w'), indent=1)
print(f'done [{time.time()-t0:.0f} s]')
