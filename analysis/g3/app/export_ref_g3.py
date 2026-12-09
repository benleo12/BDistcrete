#!/usr/bin/env python3
"""A larger reference bundle for a trained three-generator export (lmx_pythia, app/): the event vectors a(Phi) of every
member and the observables of NPER events of each training run, drawn as the training draws its reference
(numpy default_rng(50000 + run).choice(n, NPER, replace=False), run by run in the data set's order, as the training assembles it), with the trained
members of <M>_trunk.pt and r2_ladder's own functions (build_feats, the feature standardization of the export with the
features passed through float16 as the training's memory map stores them, emb_all, the member's A layer). The networks
are unchanged; only the reference grows (at G = 3 the training's 1150000 // 1080 = 1064 per run gives each generator
383k events, against 575k at G = 2; NPER = 1597 restores the G = 2 count, as REF_TOTAL = 1725000 does in training).

    cd lmx_runs/pythia/run && BEAM_PHOTONS=remove python ../app/export_ref_g3.py G3S9s0 1597 [--runs N] [--check]
writes app/inputs/reference_<TAG>R<NPER>.npz (the observables as build_inputs.py writes them, nch included) and
app/inputs/ae_<TAG>R<NPER>.npz (AE, (ENS, N, K) float32). --check (with NPER = the export's own) compares the first
--runs runs with the export's AE and its reference observables and writes app/inputs/export_check_<TAG>.json.
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np

p = argparse.ArgumentParser(); p.add_argument('tag'); p.add_argument('nper', type=int)
p.add_argument('--runs', type=int, default=0); p.add_argument('--check', action='store_true')
p.add_argument('--data', default=os.environ.get('DM_DATA', 'data_g3_nb'))
p.add_argument('--workers', type=int, default=int(os.environ.get('WORKERS', '20')))
a = p.parse_args()
APP = os.path.dirname(os.path.abspath(__file__)); M = f'output/models/MIX{a.tag}'
c = np.load(f'{M}_cond.npz', mmap_mode='r')
meta = json.load(open(f'{a.data}/meta.json'))
os.environ['LADDER_HEAD_KIND'] = str(c['head_kind'])
os.environ['LADDER_ACT'] = str(c['act']); os.environ['LADDER_EMB_SCALE'] = str(c['emb_scale'])
os.environ['LADDER_K'] = str(int(c['K_bilinear']))
os.environ['LADDER_MIX_SPLIT3'] = f"{len(meta['s_box'])},{len(meta['h_box'])},{len(meta['p_box'])}"
os.environ['LADDER_MIX_SPLIT'] = f"{len(meta['s_box'])},{len(meta['h_box'])}"
sys.path.insert(0, os.getcwd())
import torch
import pandas as pd
import r2_ladder as R
import score_obs as SO
assert SO.REMOVE, 'BEAM_PHOTONS=remove: the observables of the application are photon-free'
t0 = time.time()
assert not bool(c['additive']) and c['AE'].shape[-1] == int(c['K_bilinear'])
# the training assembles its reference run by run in the data set's order (stage_mixture's cfg['train'] = meta.json),
# which is not the export's stored train_rids order
rids = [int(m_['rid']) for m_ in meta['train']]
assert sorted(rids) == sorted(int(r) for r in c['train_rids']), 'meta.json and the export hold different training runs'
if a.runs:
    rids = rids[:a.runs]
t = torch.load(f'{M}_trunk.pt', map_location='cpu', weights_only=False)
FMU, FSD = torch.as_tensor(np.asarray(t['feat_mu'])).float(), torch.as_tensor(np.asarray(t['feat_sd'])).float()
assert np.allclose(np.asarray(t['feat_mu']), c['feat_mu']) and np.allclose(np.asarray(t['feat_sd']), c['feat_sd'])
models = []
for mi, st in enumerate(t['models']):
    m = R.make_model(len(FMU), int(c['ntheta']), int(c['K_bilinear'])); m.load_state_dict(st); m.eval()
    g = getattr(m, 'g', m); g.emb_scale = float(c['emb_scale_used'][mi]); g.emb_auto = False
    models.append(m)
OBS = ('1_minus_thrust', 'B_total', 'rho_heavy', 'mult_total', 'nbaryon', 'strange')


def one(rid):
    torch.set_num_threads(int(os.environ.get('NTHREADS', '4')))
    d = np.load(f'{a.data}/particles_full_{rid:04d}.npz'); part, msk = d['particles'], d['mask']
    csv = f'{a.data}/shapes_run_{rid:04d}.csv'; SO.check_csv(csv); sh = pd.read_csv(csv)
    n = len(msk); assert len(sh) == n
    idx = np.random.default_rng(50000 + rid).choice(n, min(a.nper, n), replace=False)
    pi, mi_ = part[idx], msk[idx]; nb = SO.n_beam(pi, mi_)
    o = {'1_minus_thrust': sh['1_minus_thrust'].values[idx], 'B_total': sh['B_total'].values[idx],
         'rho_heavy': sh['rho_heavy'].values[idx],
         'mult_total': SO.mult_total(sh['mult_total'].values[idx], pi, mi_, where=f'{a.data} run {rid}', nb=nb),
         'nbaryon': d['nbaryon'][idx].astype(np.float32), 'strange': SO.strange_frac(pi, mi_, nb=nb).astype(np.float32)}
    nc = ((pi[..., 5] != 0) & mi_.astype(bool)).sum(1).astype(np.int16)
    f, mk = R.build_feats(pi, mi_, True)
    f = torch.from_numpy(f.numpy().astype(np.float16).astype(np.float32)); mk = torch.from_numpy(mk.numpy().astype(np.uint8).astype(np.float32))
    f = R.apply_feature_norm(f, mk, FMU, FSD)
    with torch.no_grad():
        ae = np.stack([m.A(R.emb_all(m, f, mk)).numpy().astype(np.float32) for m in models])
    return ae, o, nc


with mp.get_context('fork').Pool(a.workers) as pool:
    res = []
    for k, r_ in enumerate(pool.imap(one, rids, chunksize=2)):
        res.append(r_)
        if k % 60 == 0:
            print(f'{k + 1}/{len(rids)} runs [{time.time() - t0:.0f} s]', flush=True)
AE = np.concatenate([r_[0] for r_ in res], axis=1)
obs = {o: np.concatenate([r_[1][o] for r_ in res]) for o in OBS}; nch = np.concatenate([r_[2] for r_ in res]); del res
N = AE.shape[1]
if a.check:
    assert N == c['AE'].shape[1], f'--check needs the export\'s own count per run: {N} events, the export has {c["AE"].shape[1]}'
    r = np.load(f'{M}_ref.npz', mmap_mode='r'); ref = np.load(f'{APP}/inputs/reference_{a.tag}.npz')
    dA = float(np.abs(AE - c['AE'][:, :N]).max()); sA = float(np.abs(c['AE'][:, :N]).max())
    res = dict(tag=a.tag, nper=a.nper, runs=len(rids), events=N, AE_max_abs_diff=dA, AE_max_abs=sA,
               obs_max_abs_diff={o: float(np.abs(obs[o] - np.asarray(r[o][:N], obs[o].dtype)).max()) for o in OBS},
               nch_equal=bool(np.array_equal(nch, ref['nch'][:N])))
    json.dump(res, open(f'{APP}/inputs/export_check_{a.tag}.json', 'w'), indent=1); print(json.dumps(res, indent=1))
else:
    out = f'{a.tag}R{a.nper}'
    np.savez(f'{APP}/inputs/reference_{out}.npz', nch=nch, **obs, nper=np.array(a.nper), train_rids=np.array(rids),
             source=np.array(f'export_ref_g3.py {a.tag} {a.nper} ({a.data})'),
             export=np.array(os.path.realpath(f'{M}_cond.npz')), beam_photons=np.array('remove'))
    np.savez(f'{APP}/inputs/ae_{out}.npz', AE=AE)
    print(f'{out}: {N} events ({len(rids)} runs x {a.nper}), <nch> = {nch.mean():.4f}')
print(f'done [{time.time() - t0:.0f} s]')
