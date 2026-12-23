#!/usr/bin/env python3
"""unseen_ref: write uref_ladder/r2_ladder.py from g3sec3/dctr/code/r2_ladder.py (md5 3a5a18fa) with one addition,
active only with UREF_MODELS set (scoring, LADDER_SCORE_LIGHT=1): next to the reference draw every run was trained
with (seen), a second draw of the same run (unseen) from its reserved fifth (fit_split), without the 4000 events of
the learning fit (wifi_embed.py), and the closure of a list of trained ensembles on both, bins of the seen one."""
import hashlib, sys
src, dst = sys.argv[1:3]
s = open(src).read()
assert hashlib.md5(s.encode()).hexdigest() == '3a5a18fa15b11ee8a9954191387f2629'


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("def fit_split(rid, n, ref_idx, frac):", '''UREF = os.environ.get('UREF_MODELS', '')       # json list of [name, head kind, model file, emb store]
UREF_PER_RUN = int(os.environ.get('UREF_PER_RUN', '0'))    # unseen events per run (0: as many as the reference)
UREF_SUB = int(os.environ.get('UREF_SUB', '0'))            # also score the first UREF_SUB events of each run's draw
UREF_OUT = os.environ.get('UREF_OUT', '')
UROWS, UIDX, UCHK = {}, {}, {}


def uref_draw(rid, n, idx):
    """(unseen indices, the learning fit's 4000, fit set) of one run"""
    fit, train = fit_split(rid, n, idx, FIT_FRAC)
    sub = np.random.default_rng(90000 + rid).choice(fit, min(4000, len(fit)), replace=False)   # wifi_embed.py
    pool = np.setdiff1d(fit, sub)
    k = UREF_PER_RUN or len(idx)
    if os.environ.get('UREF_OLD_DRAW', '') == '1':
        # first the draw of lmx_runs/arch/unseen (seed 60000 + rid, from the whole reserved set), then disjoint ones
        old = np.random.default_rng(60000 + rid).choice(fit, len(idx), replace=False)
        u = np.concatenate([old, np.random.default_rng(120000 + rid).choice(np.setdiff1d(fit, old), k - len(idx), replace=False)])
        assert not np.isin(u, idx).any() and not np.isin(u, train).any() and len(np.unique(u)) == k
        return u, sub, fit
    assert k <= len(pool), f'run {rid}: {k} unseen events asked of {len(pool)}'
    u = np.random.default_rng(120000 + rid).choice(pool, k, replace=False)
    assert not np.isin(u, idx).any() and not np.isin(u, train).any() and not np.isin(u, sub).any()
    assert len(np.unique(u)) == len(u) and np.isin(idx, train).all()
    return u, sub, fit


def fit_split(rid, n, ref_idx, frac):''')

rep('''                SH[rid]['mult_total'] = _m
        elif _remove:
''', '''                if UREF:
                    _u, _, _fit = uref_draw(rid, n, idx); UIDX[rid] = _u
                    _pu, _mu = part[_u], msk[_u]; _nbu = _SO.n_beam(_pu, _mu)
                    STR[rid][_u] = _SO.strange_frac(_pu, _mu, nb=_nbu).astype(np.float32)
                    _m[_u] = _SO.mult_total(SH[rid]['mult_total'].values[_u], _pu, _mu, where=f'{DATA} run {rid} unseen', nb=_nbu)
                    _uf, _um = build_feats(_pu, _mu, cfg['flavor'])
                    UROWS[rid] = (_uf.numpy().astype(np.float16), _um.numpy().astype(np.uint8))
                    # exact copies of an unseen event among the events the networks could see (same three shapes)
                    _sh = SH[rid]; _key = np.stack([_sh[c].values for c in ('1_minus_thrust', 'B_total', 'rho_heavy')], 1)
                    _kv = np.ascontiguousarray(_key).view([('', _key.dtype)]*3).ravel()
                    _tr = np.setdiff1d(np.arange(n), _fit)
                    UCHK[rid] = dict(n=int(n), n_ref=int(len(idx)), n_fit=int(len(_fit)), n_unseen=int(len(_u)),
                                     copies_in_train=int(np.isin(_kv[_u], _kv[_tr]).sum()),
                                     copies_in_ref=int(np.isin(_kv[_u], _kv[idx]).sum()),
                                     zero_shape=int((_key[_u] == 0).all(1).sum()))
                SH[rid]['mult_total'] = _m
        elif _remove:
''')

rep('''    step = 0; best = None; traj = []
''', '''    if UREF:
        _hn = json.dumps({str(r): list(map(float, t)) for r, t in cfg['held'].items()})
        _trn = list(cfg['train']); os.makedirs(UREF_OUT, exist_ok=True)
        _uf, _um, _uobs = [], [], {o: [] for o in OBS}
        for rid in _trn:
            _f16, _m8 = UROWS.pop(rid)
            f = torch.from_numpy(_f16.astype(np.float32)); mk = torch.from_numpy(_m8.astype(np.float32))
            _uf.append(apply_feature_norm(f, mk, FMU, FSD)); _um.append(mk)
            for o in OBS: _uobs[o].append(obsvals(rid, o, UIDX[rid]))
        _uobs = {o: np.concatenate(v) for o, v in _uobs.items()}
        for o in OBS: register_sorted(_uobs[o])
        _SETS = {'seen': (ref_f, ref_m, robs), 'unseen': (torch.cat(_uf).to(DEV), torch.cat(_um).to(DEV), _uobs)}
        del _uf, _um
        if os.environ.get('UREF_SUBS', '') == '1' and len(ref_f)//len(_trn) <= UREF_SUB: _SKIP = ('seen',)     # nothing to subdivide
        else: _SKIP = ()
        print(f'[{tag}] UREF: seen {len(_SETS["seen"][0])}, unseen {len(_SETS["unseen"][0])} events, bins of the seen reference', flush=True)
        json.dump(dict(train={str(r): list(map(float, cfg['train'][r])) for r in _trn}, held=json.loads(_hn), obs=OBS,
                       check={str(r): UCHK[r] for r in _trn},
                       obs_mean={k: {o: float(np.mean(v[2][o])) for o in OBS} for k, v in _SETS.items()}),
                  open(f'{UREF_OUT}/meta_{os.environ["UREF_GROUP"]}.json', 'w'))
        for _name, _kind, _path, _store in json.loads(UREF):
            G_ = globals()
            G_['HEAD_KIND'], G_['EMB_STORE'] = _kind, _store
            G_['CONCAT'] = _kind in CONCAT_KINDS; G_['LATE'] = _kind in ('concat_late_geometric', 'concat_late_geometric3')
            # the split this model was trained with, from its own record
            _fp = _path.replace('_trunk.pt', '_fitsplit.npz').replace('_concat.pt', '_fitsplit.npz')
            _bad = 0
            if not os.path.exists(_fp):
                assert os.environ.get('UREF_OLD_DRAW', '') == '1', f'{_name}: no stored split'
                print(f'[{tag}] {_name}: NO STORED SPLIT, the recomputed one is used', flush=True)
            else: _fs = np.load(_fp)
            for rid in (_trn if os.path.exists(_fp) else []):
                _ft = _fs[f'fit_{rid}']
                _bad += int(not np.array_equal(_ft, FITIDX[rid])) + int((~np.isin(UIDX[rid], _ft)).any()) + int(np.isin(SUBIDX[rid], _ft).any())
            assert _bad == 0, f'{_name}: the stored split differs in {_bad} checks'
            if os.path.exists(_fp): print(f'[{tag}] {_name}: stored split of {len(_trn)} runs equal to this one, every unseen event in it, no seen one', flush=True)
            _sv = torch.load(_path, map_location=DEV, weights_only=False)
            _scales = _sv['emb_scale'] if CONCAT else list(np.load(_path.replace('_trunk.pt', '_cond.npz'))['emb_scale_used'])
            models[:] = [make_model(Cdim, cfg['ntheta'], K).to(DEV) for _ in _sv['models']]
            for _m, _sc, _st in zip(models, _scales, _sv['models']):
                _tgt = getattr(_m, 'g', _m); _tgt.emb_scale = float(_sc); _tgt.emb_auto = False
                _m.load_state_dict(_st); _m.eval()
            for _set, (ref_f, ref_m, robs) in [(k_, v_) for k_, v_ in _SETS.items() if k_ not in _SKIP]:
                _todo = [r for r in cfg['held'] if not os.path.exists(f'{UREF_OUT}/{_name}__{_set}__{r}.npz')]
                if not _todo: continue
                Nref = len(ref_f); _nr = len(_trn); _np = Nref//_nr; _t0 = _time.time()
                Es = embeddings(); _ws = []
                for rid in (_todo[::-1] if os.environ.get('UREF_REVERSE') == '1' else _todo):
                    if os.path.exists(f'{UREF_OUT}/{_name}__{_set}__{rid}.npz'): continue      # another task made it
                    th = torch.tensor(tn(cfg['held'][rid]), device=DEV).float().expand(Nref, cfg['ntheta'])
                    with torch.no_grad():
                        _fm = [fval(m, E, th).cpu().numpy() for m, E in zip(models, Es)]
                    if CONCAT and not LATE:
                        for E in Es: E.clear()
                    f = np.mean(_fm, 0)                       # logits_at: the mean of the members' logits
                    rec = {}
                    _sel = {'': None}
                    if UREF_SUB and UREF_SUB < _np:
                        _sel['sub_'] = (np.arange(Nref) % _np) < UREF_SUB
                    for _pre, _q in _sel.items():
                        fq = f if _q is None else f[_q]
                        w, neff = weights_from(fq, 1.0); uni = np.full(len(fq), 1.0/len(fq))
                        W, NB_, WU, WM = [], [], [], []
                        for o in OBS:
                            ro = robs[o] if _q is None else robs[o][_q]
                            ot = obsvals(rid, o, rep_idx[rid]); b = BINS[(rid, o)]
                            p, nb = pulls(ro, w, ot, b); W.append(width_of(p)); NB_.append(nb)
                            WU.append(width_of(pulls(ro, uni, ot, b)[0])); WM.append(float(np.sum(w*ro)))
                        rec.update({_pre + 'width': np.array(W), _pre + 'nbins': np.array(NB_), _pre + 'width_uniform': np.array(WU),
                                    _pre + 'wmean': np.array(WM), _pre + 'neff': neff})
                    if os.environ.get('UREF_SUBS', '') == '1' and UREF_SUB and UREF_SUB < _np:
                        # every disjoint subset of UREF_SUB events per run: the scatter of the width with the draw
                        sw, sn = [], []; pos = np.arange(Nref) % _np
                        for _j in range(_np//UREF_SUB):
                            q = np.flatnonzero((pos >= _j*UREF_SUB) & (pos < (_j + 1)*UREF_SUB)); w = weights_from(f[q], 1.0)[0]
                            pn = [pulls(robs[o][q], w, obsvals(rid, o, rep_idx[rid]), BINS[(rid, o)]) for o in OBS]
                            sw.append([width_of(p) for p, _ in pn]); sn.append([nb for _, nb in pn])
                        rec.update(subs_width=np.array(sw), subs_nbins=np.array(sn))
                    fd = f.astype(np.float64).reshape(_nr, _np); mx = fd.max()
                    rec.update(f_run=fd.mean(1), f2_run=(fd**2).mean(1), sp_run=np.logaddexp(0.0, fd).mean(1),
                               lme=float(mx + np.log(np.mean(np.exp(fd - mx)))),
                               ew_run=np.exp(fd - mx).mean(1), ew2_run=np.exp(2*(fd - mx)).mean(1), fmax=mx,
                               fm_run=np.stack([x.astype(np.float64).reshape(_nr, _np).mean(1) for x in _fm]),
                               neff_m=np.array([weights_from(x, 1.0)[1] for x in _fm]),
                               lme_m=np.array([float(x.max() + np.log(np.mean(np.exp(x.astype(np.float64) - x.max())))) for x in _fm]),
                               held_mean=np.array([float(np.mean(obsvals(rid, o, rep_idx[rid]))) for o in OBS]),
                               n_ref=Nref, n_report=len(rep_idx[rid]))
                    _fn = f'{UREF_OUT}/{_name}__{_set}__{rid}'
                    np.savez(_fn + '.tmp.npz', **rec); os.replace(_fn + '.tmp.npz', _fn + '.npz')
                    _ws.append(np.mean(rec['width']))
                print(f'[{tag}] {_name} {_set}: {len(_ws)} points in {_time.time() - _t0:.0f} s, mean width (ndf) {np.mean(_ws) if _ws else 0:.4f}', flush=True)
                del Es
        if os.environ.get('UREF_CACHE', '').startswith('/local1/bassi/lmx_uref_cache'):
            import shutil
            shutil.rmtree(_uc, ignore_errors=True); print(f'[{tag}] UREF: {_uc} removed: {not os.path.exists(_uc)}', flush=True)
        print(f'[{tag}] UREF DONE', flush=True)
        raise SystemExit(0)
    step = 0; best = None; traj = []
''')
# cache of the staged rows of the two draws and of the observables (scratch, removed at the end), so that a
# preempted task restarts in a minute; the feature standardization is the one stored with the models
rep("    _order = list(cfg['train']) + list(cfg['held'])\n", """    if UREF and os.environ.get('UREF_GROUP', '') in ('mix3subs', 'mix2subs') and DEV == 'cuda':
        # node-local, removed at the end of the task; at least 8 GB must be free
        try:
            os.makedirs('/local1/bassi/lmx_uref_cache', exist_ok=True); _sf = os.statvfs('/local1/bassi/lmx_uref_cache')
            if _sf.f_bavail*_sf.f_frsize > 8*2**30: os.environ['UREF_CACHE'] = '/local1/bassi/lmx_uref_cache'
        except OSError as _e: print(f'[{tag}] UREF: no local cache ({_e})', flush=True)
    if UREF and os.environ.get('UREF_CACHE', ''):
        _uc = f'{os.environ["UREF_CACHE"]}/{os.path.basename(DATA)}_{_nref_per}_{UREF_PER_RUN}'
        os.makedirs(_uc, exist_ok=True); print(f'[{tag}] UREF cache {_uc}: {len(os.listdir(_uc))} files', flush=True)
        _stage_raw = _stage_one
        def _stage_one(rid):
            c = f'{_uc}/{rid}.npz'; tr = rid in cfg['train']
            if os.path.exists(c):
                d = np.load(c)
                if not tr:
                    SH[rid] = pd.DataFrame({o: d[f'sh_{o}'] for o in cfg['obs']}); NB[rid] = d['nb']; STR[rid] = d['str']
                    P[rid] = None; return
                n = int(d['n']); idx, u = d['idx'], d['uidx']; q = np.concatenate([idx, u])
                assert np.array_equal(idx, np.random.default_rng(50000 + rid).choice(n, min(_nref_per, n), replace=False))
                def full(v):
                    x = np.full(n, np.nan, v.dtype); x[q] = v; return x
                SH[rid] = pd.DataFrame({o: full(d[f'sh_{o}']) for o in cfg['obs']}); NB[rid] = full(d['nb']); STR[rid] = full(d['str'])
                SUBIDX[rid] = idx; UIDX[rid] = u; Psub[rid] = (None, None)
                REFROWS[rid] = (d['rf'], d['rm']); UROWS[rid] = (d['uf'], d['um']); UCHK[rid] = json.loads(str(d['chk']))
                FITIDX[rid], TRAINIDX[rid] = fit_split(rid, n, idx, FIT_FRAC)
                return
            _stage_raw(rid)
            q = np.concatenate([SUBIDX[rid], UIDX[rid]]) if tr else slice(None)
            x = {f'sh_{o}': SH[rid][o].values[q] for o in cfg['obs']}; x.update(nb=NB[rid][q], str=STR[rid][q])
            if tr:
                HEAD.pop(rid)
                x.update(n=np.int64(len(SH[rid])), idx=SUBIDX[rid], uidx=UIDX[rid], rf=REFROWS[rid][0], rm=REFROWS[rid][1],
                         uf=UROWS[rid][0], um=UROWS[rid][1], chk=np.array(json.dumps(UCHK[rid])))
            t_ = f'{_uc}/{rid}.{os.uname().nodename}.{os.getpid()}.tmp.npz'
            np.savez_compressed(t_, **x); os.replace(t_, c)
    _order = list(cfg['train']) + list(cfg['held'])
""")
rep("""    elif MMAP:
        FMU, FSD = fit_feature_norm([HEAD[r][0] for r in cfg['train']], [HEAD[r][1] for r in cfg['train']])
""", """    elif UREF:
        _nz = [torch.load(p_, map_location='cpu', weights_only=False) if p_.endswith('_concat.pt') else np.load(p_.replace('_trunk.pt', '_cond.npz'))
               for _, _, p_, _ in json.loads(UREF)]
        _nz = [(torch.as_tensor(z_['feat_mu']).cpu(), torch.as_tensor(z_['feat_sd']).cpu()) for z_ in _nz]
        assert all(torch.equal(z_[0], _nz[0][0]) and torch.equal(z_[1], _nz[0][1]) for z_ in _nz), 'the models differ in their standardization'
        FMU, FSD = _nz[0]
    elif MMAP:
        FMU, FSD = fit_feature_norm([HEAD[r][0] for r in cfg['train']], [HEAD[r][1] for r in cfg['train']])
""")
open(dst, 'w').write(s)
