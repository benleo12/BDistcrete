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
# ---- 2. the inputs against the training data ----------------------------------------------------
gen_of = lambda th_: 1 if th_[-2] > 0.5 else (2 if th_[-1] > 0.5 else 0); GEN = ['sherpa', 'herwig', 'pythia']
tr = sorted(cfg['train']); pick = [r for g in range(3) for r in [x for x in tr if gen_of(cfg['train'][x]) == g][::max(1, len([x for x in tr if gen_of(cfg['train'][x]) == g])//40)][:40]]
feats = {g: [] for g in range(3)}; rawz = {g: [] for g in range(3)}; species = {g: {} for g in range(3)}; nsmall = {g: [0, 0] for g in range(3)}
for r in pick:
    g = gen_of(cfg['train'][r]); dz = np.load(f'{DATA}/particles_full_{r:04d}.npz'); p_, m_ = dz['particles'][:4000], dz['mask'][:4000].astype(bool)
    ff = build_feats(p_, m_, True)[0].numpy()[m_]; feats[g].append(ff); rawz[g].append(p_[..., 0][m_])
    sp = np.round(p_[m_][:, 3:6], 3)
    for key, cnt in zip(*np.unique(sp, axis=0, return_counts=True)):
        species[g][tuple(key.tolist())] = species[g].get(tuple(key.tolist()), 0) + int(cnt)
    nsmall[g][0] += int((p_[..., 0][m_] <= raw[0]).sum()); nsmall[g][1] += int(m_.sum())
feats = {g: np.concatenate(v) for g, v in feats.items()}; rawz = {g: np.concatenate(v) for g, v in rawz.items()}
log(f'training sample: {", ".join(f"{GEN[g]} {len(feats[g])} particles" for g in range(3))}')
cmp = []
for j in real:
    row = dict(particle=int(j), raw=[float(x) for x in pe[0, j]])
    for g in range(3):
        rank = [(feats[g][:, q] < f_ev[j, q]).mean() for q in range(len(FN))]
        out_ = [FN[q] for q in range(len(FN)) if f_ev[j, q] < feats[g][:, q].min() or f_ev[j, q] > feats[g][:, q].max()]
        sp = tuple(np.round(pe[0, j, 3:6], 3).tolist()); frac = species[g].get(sp, 0)/max(sum(species[g].values()), 1)
        row[GEN[g]] = dict(rank=[float(x) for x in rank], outside_range=out_, species_fraction=frac)
    cmp.append(row)
sus = [r for r in cmp if r['particle'] == jstar][0]
for g in range(3):
    log(f'  suspect vs {GEN[g]:6s}: feature ranks {np.round(sus[GEN[g]]["rank"], 6).tolist()}, outside range: {sus[GEN[g]]["outside_range"]}, '
        f'its species ({np.round(raw[3:6], 3).tolist()}) is {100*sus[GEN[g]]["species_fraction"]:.4f} % of particles; particles with z <= its z: {nsmall[g][0]} of {nsmall[g][1]}; '
        f'smallest z {rawz[g].min():.3e}')
anyout = [(r['particle'], g, r[g]['outside_range']) for r in cmp for g in GEN if r[g]['outside_range']]
log(f'particles of the event outside a training range: {anyout}')
res['inputs'] = dict(feature_names=FN, per_particle=cmp, suspect=int(jstar), training_runs=pick,
                     training_min_z={GEN[g]: float(rawz[g].min()) for g in range(3)},
                     training_feature_min={GEN[g]: feats[g].min(0).tolist() for g in range(3)}, training_feature_max={GEN[g]: feats[g].max(0).tolist() for g in range(3)},
                     n_particles_z_le_suspect={GEN[g]: nsmall[g] for g in range(3)})
# ---- 3. how often a log ratio below -10 occurs at an event's own point ----------------------------
B = np.load(f'{APP}/output/wifi_G3X9s0_basis.npz'); dg = [i*ENS + i for i in range(ENS)]
cnt = {}
nr = np.asarray(B['num_rid']); zf = np.asarray(B['num_f'], np.float64)[:, dg].mean(1)
gr = np.array([gen_of(cfg['train'][int(r)]) for r in nr])
cnt['fit_set'] = {GEN[g]: dict(n=int((gr == g).sum()), below10=int((zf[gr == g] < -10).sum()), below7=int((zf[gr == g] < -7).sum()), min=float(zf[gr == g].min())) for g in range(3)}
AE = np.load(EXP)['AE']; nref = AE.shape[1]//len(tr); refo = list(cfg['train'])
zr = np.empty(AE.shape[1]); gref = np.empty(AE.shape[1], int)
for k, r in enumerate(refo):
    sl = slice(k*nref, (k + 1)*nref); bt = btilde(cfg['train'][r])
    zr[sl] = np.einsum('ink,ik->n', AE[:, sl].astype(np.float64), bt).mean() if False else np.einsum('ink,ik->in', AE[:, sl].astype(np.float64), bt).mean(0)
    gref[sl] = gen_of(cfg['train'][r])
cnt['reference_own_run'] = {GEN[g]: dict(n=int((gref == g).sum()), below10=int((zr[gref == g] < -10).sum()), below7=int((zr[gref == g] < -7).sum()), min=float(zr[gref == g].min())) for g in range(3)}
hl = {g: [] for g in range(3)}; low = []
for r, th_ in zip([int(x) for x in B['held_rids']], B['held_theta']):
    zh = np.asarray(B[f'held_f_{r}'], np.float64)[:, dg].mean(1); g = gen_of(th_); hl[g].append(zh)
    for e in np.flatnonzero(zh < -7):
        low.append((r, int(e), float(zh[e])))
cnt['held_all_events'] = {GEN[g]: dict(n=int(sum(len(x) for x in hl[g])), below10=int(sum((x < -10).sum() for x in hl[g])), below7=int(sum((x < -7).sum() for x in hl[g])),
                                       min=float(min(x.min() for x in hl[g]))) for g in range(3)}
for k, v in cnt.items():
    log(f'{k:18s}: ' + '; '.join(f'{g} {x["below10"]} below -10, {x["below7"]} below -7 of {x["n"]} (min {x["min"]:.2f})' for g, x in v.items()))
# do the held-out events below -7 carry a particle like the suspect?
chk = []
for r, e, zz in low:
    dz = np.load(f'{DATA}/particles_full_{r:04d}.npz'); p_, m_ = dz['particles'][e], dz['mask'][e].astype(bool)
    chk.append(dict(rid=r, event=e, z=zz, min_energy_fraction=float(p_[m_, 0].min()),
                    has_suspect_species=bool(np.any(np.all(np.isclose(np.round(p_[m_][:, 3:6], 3), np.round(raw[3:6], 3)), 1)))))
    log(f'  held-out event {e} of run {r}: log ratio {zz:.2f}, smallest energy fraction {chk[-1]["min_energy_fraction"]:.3e}, suspect species {chk[-1]["has_suspect_species"]}')
res['counts'] = cnt; res['held_below7'] = chk
json.dump(res, open(f'{N}/out/diag_ablate.json', 'w'), indent=1, default=float)
log('done')
