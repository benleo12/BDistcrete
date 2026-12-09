"""Retrain list for the photon-free checkpoint selection: every network the paper quotes, with its original recipe
(train_p2.sbatch, train_mixgeo.sbatch, kscan_submit.sh, widebox_submit.sh, LOG.md), except MIXGEOV3S9 and
MIXP2v3fullcat0, already retrained as arch FAC324s0 / CAT324s0 (bitwise equal, same checkpoint).
One line per training: KEY=VALUE pairs read by train_resel.sbatch.
  OUT   result name (as published, in resel/work/output)   KIND  ladder (r2_ladder.py) | mix (stage_mixture.py)
  OLDM  the published network (lmx_runs/maxent_code/output/models)  OLDR  its training record (output/published)"""
L = '/mnt/beegfs/bassi/reweighting/lmx_runs'
rows = []
def ladder(out, stage, net, seed, K, tag, steps=324000, mem=160, **kw):
    ext = '_trunk.pt' if net == 'fac' else '_concat.pt'
    d = dict(OUT=out, KIND='ladder', STAGE=stage, NET=net, SEED=seed, K=K, STEPS=steps, TAG=tag, MEM=mem,
             OLDM=f'{stage}_{tag}{ext}', OLDR=f'{out}.json')
    d.update(kw); rows.append(d)
ABC = dict(ABCDATA=f'{L}/gen/data_abc', ABCDESIGN=f'{L}/gen/designs')
for s in range(3):
    ladder(f'p2augfull_A_fac_s{s}', 'A', 'fac', s, 48, f'P2augfullfac{s}', **ABC)
    ladder(f'p2aug_B_fac_s{s}', 'B', 'fac', s, 48, f'P2augfac{s}', **ABC)
    ladder(f'p2augfull_A_cat_s{s}', 'A', 'cat', s, 48, f'P2augfullcat{s}', **ABC)
    ladder(f'p2augfull_B_cat_s{s}', 'B', 'cat', s, 48, f'P2augfullcat{s}', **ABC)
for s in range(2):
    ladder(f'p2augfull_C_fac_s{s}', 'C', 'fac', s, 48, f'P2augfullfac{s}', **ABC)
    ladder(f'p2augfull_C_cat_s{s}', 'C', 'cat', s, 48, f'P2augfullcat{s}', **ABC)
ladder('p2aug_C_fac_s2', 'C', 'fac', 2, 48, 'P2augfac2', **ABC)
ladder('p2aug_C_cat_s2', 'C', 'cat', 2, 48, 'P2augcat2', **ABC)
EF = dict(EDATA='data_stagePURE17_v3', ECSV='stageE_design_v3all.csv', FDATA='data_stagePURE17_v3', FCSV='stageF_design_v3all.csv')
for st in 'EF':
    for net in ('fac', 'cat'):
        for s in range(3):
            ladder(f'p2v3full_{st}_{net}_s{s}', st, net, s, 48, f'P2v3full{net}{s}', mem=200, **EF)
for K in (1, 2, 3, 4, 6, 8, 16):
    for st in 'ABC':
        ladder(f'p2augK{K}_{st}_fac_s0', st, 'fac', 0, K, f'P2augK{K}fac0', **ABC)
for K in (1, 2, 4, 6, 8, 9, 10, 12, 16, 24, 32, 45):
    ladder(f'p2v3K{K}_E_fac_s0', 'E', 'fac', 0, K, f'P2v3K{K}fac0', mem=200, **EF)
W = dict(WDATA=f'{L}/gen/data_widebox', NREF=63000, DUMP=1)
ladder('p2wb18single_W_fac_s0', 'W', 'fac', 0, 48, 'P2wb18singlefac0', steps=18000, mem=64,
       WCSV=f'{L}/gen/designs/stageW_design.csv', REFRUNS=9010, **W)
ladder('p2wb18pool_W_fac_s0', 'W', 'fac', 0, 48, 'P2wb18poolfac0', steps=18000, mem=64,
       WCSV=f'{L}/gen/designs/stageW_design.csv', **W)
for r in range(9100, 9106):
    ladder(f'p2wb18local{r}_W_fac_s0', 'W', 'fac', 0, 48, f'P2wb18local{r}fac0', steps=18000, mem=64,
           WCSV=f'{L}/gen/designs/stageW_local_{r}.csv', **W)
def mix(out, tag, head, seed, ens=4, steps=324000, ckpt='', oldm=None, oldr=None):
    ext = '_trunk.pt' if head == 'geometric' else '_concat.pt'
    rows.append(dict(OUT=out, KIND='mix', HEAD=head, SEED=seed, ENS=ens, K=48, STEPS=steps, TAG=tag, MEM=300,
                     CKPT=ckpt, OLDM=oldm or f'{tag}{ext}', OLDR=oldr or f'{out}.json'))
mix('stage_mixture_MIXGEOV3S9s1', 'MIXGEOV3S9s1', 'geometric', 1)
mix('stage_mixture_MIXGEOV3S9s2', 'MIXGEOV3S9s2', 'geometric', 2)
mix('p2v3full_MIX_cat_s1', 'MIXP2v3fullcat1', 'concat_geometric', 1)
mix('p2v3full_MIX_cat_s2', 'MIXP2v3fullcat2', 'concat_geometric', 2)
mix('stage_mixture_MIXGEOV3M8S9', 'MIXGEOV3M8S9', 'geometric', 0, ens=8)
mix('stage_mixture_MIXGEOV3S27F', 'MIXGEOV3S27F', 'geometric', 0, steps=972000, ckpt=12000)
# longest first, so the queue finishes early: S27F, the DCTR mixtures, the mixtures, E/F, the E K scan, A-C, W
order = lambda d: (0 if d['OUT'].endswith('S27F') else 1 if d.get('HEAD') == 'concat_geometric' else
                   2 if d['KIND'] == 'mix' else 3 if d.get('STAGE') in 'EF' and d['K'] == 48 else
                   4 if d.get('STAGE') == 'E' else 5 if d.get('STAGE') in 'ABC' else 6)
rows.sort(key=order)
with open('specs.txt', 'w') as f:
    f.write(f'# {len(rows)} retrainings, written by make_specs.py\n')
    for d in rows:
        f.write(' '.join(f'{k}={v}' for k, v in d.items() if v != '') + '\n')
print(len(rows), 'lines')
