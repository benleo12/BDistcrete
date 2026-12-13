#!/usr/bin/env python3
"""Why do all members call event 71328 of the Pythia held-out run 40410 impossible (log ratio -19)?
1. the ensemble log ratio of the event recomputed from the G3X9s0 trunk and export (must give -18.774), then with
   each particle dropped in turn (mask), and with the suspect particle's features moved to the training range;
2. every network input of the event against the training data (first 4000 events of 40 training runs per generator):
   range, rank, and how often particles like the suspect occur;
3. how many events have a log ratio below -10 (and -7) at their own point: the fit-set events of all 1080 training
   runs (wifi_G3X9s0_basis num_f), the reference events (export AE at their own run's theta), all events of the 72
   held-out runs (basis held_f); and whether those events share the suspect's feature.
cwd pythia/run (read only); CPU.   python diag_ablate.py  -> out/diag_ablate.json"""
import os, sys, json, time
import numpy as np
PR = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run'; APP = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app'
N = '/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3'
os.chdir(PR); sys.path[:0] = [PR, APP]
t0 = time.time()
def log(s): print(f'{s} [{time.time()-t0:.0f} s]', flush=True)
EXP = f'{PR}/output/models/MIXG3X9s0_cond.npz'; TRK = f'{PR}/output/models/MIXG3X9s0_trunk.pt'
c = np.load(EXP, mmap_mode='r')
os.environ['LADDER_HEAD_KIND'] = 'geometric3'; os.environ.setdefault('LADDER_ACT', str(c['act']))
os.environ.setdefault('LADDER_EMB_SCALE', str(c['emb_scale'])); os.environ.setdefault('LADDER_K', str(int(c['K_bilinear'])))
NS, NH, NPY = c['B0_W0'].shape[1], c['BH0_W0'].shape[1], c['BP0_W0'].shape[1]
os.environ['LADDER_MIX_SPLIT'] = f'{NS},{NH}'; os.environ['LADDER_MIX_SPLIT3'] = f'{NS},{NH},{NPY}'; os.environ['DM_DATA'] = 'data_g3_nb'
import torch
import r2_ladder as R
from r2_ladder import build_feats, apply_feature_norm, make_model, emb_all
from mixture_cfg_g3 import mixture_cfg
cfg, _ = mixture_cfg('data_g3_nb'); DATA = cfg['data']
ENS, KB, NT, Lnl = int(c['ens']), int(c['K_bilinear']), int(c['ntheta']), int(c['nlayers'])
norm = np.asarray(c['norm'], np.float64); act = {'relu': lambda z: np.maximum(z, 0.0), 'silu': lambda z: z/(1 + np.exp(-z))}[str(c['act'])]
def bnet(pfx, mi, x):
    for li in range(Lnl):
        x = x @ c[f'{pfx}{mi}_W{li}'].T + c[f'{pfx}{mi}_b{li}']
        if li < Lnl - 1:
            x = act(x)
    return x
def btilde(theta):
    x = ((np.asarray(theta, np.float64) - norm[:, 0])/norm[:, 1]).reshape(1, -1)
    xh, xp = (float(np.clip(v, 0, 1)) for v in np.asarray(theta, np.float64)[-2:])
    return np.stack([(1 - xh - xp)*bnet('B', mi, x[:, :NS]).ravel() + xh*bnet('BH', mi, x[:, NS:NS + NH]).ravel()
                     + xp*bnet('BP', mi, x[:, NS + NH:NS + NH + NPY]).ravel() for mi in range(ENS)])
t = torch.load(TRK, map_location='cpu', weights_only=False); FMU, FSD = t['feat_mu'], t['feat_sd']
models = []
for mi, st in enumerate(t['models']):
    m = make_model(len(FMU), NT, KB); m.load_state_dict(st); m.emb_scale = float(c['emb_scale_used'][mi]); m.emb_auto = False; m.eval(); models.append(m)
def zof(part, msk, theta):
    """(n, ENS) member log ratios f_ii and (n,) the ensemble average's log ratio (w_ij = delta_ij/ENS, T = 1)"""
    f, mk = build_feats(part, msk, True); f = apply_feature_norm(f, mk, FMU, FSD)
    with torch.no_grad():
        a = np.stack([m.A(emb_all(m, f, mk)).numpy() for m in models], 1).astype(np.float64)   # (n, ENS, K)
    zm = np.einsum('nik,ik->ni', a, btilde(theta)); return zm, zm.mean(1)
FN = ['cos', 'phi', 'log z', 'log(1-cos^2)', 'log10 m', 'tag4', 'tag5']
res = {}
# ---- 1. the event and its ablation --------------------------------------------------------------
RID, EV = 40410, 71328; th = np.array(cfg['held'][RID], np.float64)
d = np.load(f'{DATA}/particles_full_{RID:04d}.npz'); P, M = d['particles'], d['mask']
pe, me = P[EV:EV + 1].copy(), M[EV:EV + 1].copy(); npart = int(me.sum())
zm, z = zof(pe, me, th)
log(f'event {EV} of run {RID}: ensemble log ratio {z[0]:.4f} (basis: -18.774), members {np.round(zm[0], 3).tolist()}, {npart} particles')
real = np.flatnonzero(me[0])
Pa = np.repeat(pe, len(real), 0); Ma = np.repeat(me, len(real), 0)
for k, j in enumerate(real):
    Ma[k, j] = 0; Pa[k, j] = 0
zma, za = zof(Pa, Ma, th)
order = np.argsort(-(za - z[0]))
rows = []
for k in order[:8]:
    j = real[k]; rows.append(dict(particle=int(j), raw=[float(x) for x in pe[0, j]], z_without=float(za[k]), members_without=np.round(zma[k], 3).tolist()))
    log(f'  without particle {j:2d} raw {np.array2string(pe[0, j].astype(np.float64), precision=8)}: log ratio {za[k]:8.3f}  members {np.round(zma[k], 2).tolist()}')
log(f'  the other {len(real) - 8} single removals: log ratio {np.sort(za)[:len(real) - 8].min():.2f} to {np.sort(za)[:len(real) - 8].max():.2f}')
res['event'] = dict(rid=RID, event=EV, z=float(z[0]), members=zm[0].tolist(), n_particles=npart, largest_changes=rows,
                    all_removals={int(real[k]): float(za[k]) for k in range(len(real))})
jstar = real[order[0]]; raw = pe[0, jstar].astype(np.float64)
log(f'suspect particle {jstar}: raw columns (z, cos, phi, log10 m, tag4, tag5) = {raw.tolist()}')
f_ev = build_feats(pe, me, True)[0].numpy()[0]
# ---- diag_axis.py: polar rotations of event 71328, and log ratio against the event axis in held-out runs ----------
def axis_cos(P_, M_):
    """|cos| of the sphericity axis (largest eigenvector of sum |p| p p^T / sum |p|, massless), per event"""
    E_ = np.where(M_, P_[..., 0], 0).astype(np.float64); c_ = P_[..., 1].astype(np.float64); f_ = P_[..., 2].astype(np.float64)
    s_ = np.sqrt(np.clip(1 - c_**2, 0, 1)); p3 = E_[..., None]*np.stack([s_*np.cos(f_), s_*np.sin(f_), c_], -1)
    T_ = np.einsum("npi,npj->nij", p3, p3); w_, v_ = np.linalg.eigh(T_); return np.abs(v_[:, 2, -1])
def rotx(P_, M_, alpha):
    """rotate every momentum by alpha about the x axis (a polar rotation of the event)"""
    Q = P_.copy(); m_ = M_.astype(bool); c_ = Q[..., 1].astype(np.float64); f_ = Q[..., 2].astype(np.float64); s_ = np.sqrt(np.clip(1 - c_**2, 0, 1))
    x, y, z = s_*np.cos(f_), s_*np.sin(f_), c_
    y2, z2 = y*np.cos(alpha) - z*np.sin(alpha), y*np.sin(alpha) + z*np.cos(alpha)
    Q[..., 1] = np.where(m_, np.clip(z2, -1, 1), 0); Q[..., 2] = np.where(m_, np.arctan2(y2, x), 0); return Q
ax0 = axis_cos(pe, me.astype(bool))[0]; log(f"event axis |cos| {ax0:.5f}")
for alpha in (0.05, 0.2, 0.5, 1.0, np.pi/2):
    Q = rotx(pe, me, alpha); zm_, z_ = zof(Q, me, th)
    log(f"  rotated by {alpha:.2f} rad about x: axis |cos| {axis_cos(Q, me.astype(bool))[0]:.4f}, log ratio {z_[0]:8.3f}, members {np.round(zm_[0], 2).tolist()}")
B = np.load(f"{APP}/output/wifi_G3X9s0_basis.npz"); dg = [i*ENS + i for i in range(ENS)]
gen_of = lambda t: "herwig" if t[-2] > 0.5 else ("pythia" if t[-1] > 0.5 else "sherpa")
held = [int(x) for x in B["held_rids"]]; ht = {int(r): t for r, t in zip(B["held_rids"], B["held_theta"])}
for g in ("sherpa", "herwig", "pythia"):
    rs = [r for r in held if gen_of(ht[r]) == g][:8]
    zs, axs = [], []
    for r in rs:
        dz = np.load(f"{DATA}/particles_full_{r:04d}.npz"); axs.append(axis_cos(dz["particles"], dz["mask"].astype(bool)))
        zs.append(np.asarray(B[f"held_f_{r}"], np.float64)[:, dg].mean(1))
    zs, axs = np.concatenate(zs), np.concatenate(axs)
    for lo_, hi_ in ((0, 0.9), (0.9, 0.99), (0.99, 0.999), (0.999, 1.01)):
        k = (axs >= lo_) & (axs < hi_)
        log(f"  {g} held-out ({len(rs)} runs): axis |cos| in [{lo_}, {hi_}): {int(k.sum())} events, log ratio mean {zs[k].mean():.3f}, 1% quantile {np.quantile(zs[k], 0.01):.2f}, min {zs[k].min():.2f}")
