#!/usr/bin/env python3
"""g3sec3/misc (fork D): the tune-sized Pythia ranges (one third of each full width, centred on Monash, narrowed
symmetrically where they would leave the box; App. propagation_before) against the spread of the e+e- tunes that
Pythia 8.317 distributes (tunes/tune_settings.json, Tune:ee 1-7): ratio = tune-sized width / spread of the tunes,
for all seven and for the LEP tunes of 2009-2013 (3 Hoeth2009, 5 and 6 Fischer2013, 7 Monash2013).
    python tune_ranges.py <out.json>"""
import json, sys
P = '/mnt/beegfs/bassi/reweighting/lmx_runs/pythia'
meta = json.load(open(f'{P}/designs/P_meta.json'))
tunes = json.load(open(f'{P}/tunes/tune_settings.json'))
out = {}
for ax, key, (lo, hi), m in zip(meta['axes'], meta['settings'], meta['box'], meta['monash']):
    h = (hi - lo)/6
    h = min(h, m - lo, hi - m)                      # narrowed symmetrically inside the box
    width = 2*h
    vals = {n: tunes[n][key] for n in '1234567'}
    sp_all = max(vals.values()) - min(vals.values())
    lep = [vals[n] for n in '3567']; sp_lep = max(lep) - min(lep)
    inside = {n: lo <= v <= hi for n, v in vals.items()}
    out[ax] = dict(setting=key, box=[lo, hi], monash=m, tune_range=[m - h, m + h], narrowed=h < (hi - lo)/6 - 1e-12,
                   tunes=vals, spread_all=sp_all, spread_lep=sp_lep,
                   ratio_all=width/sp_all if sp_all else None, ratio_lep=width/sp_lep if sp_lep else None,
                   tunes_inside_box=inside)
    print(f"{ax:16s} range {m-h:.4g}-{m+h:.4g} width {width:.4g} | tunes {sorted(vals.values())} | "
          f"spread all {sp_all:.4g} ratio {width/sp_all:.2f} | LEP 3,5,6,7 spread {sp_lep:.4g} ratio "
          f"{(width/sp_lep if sp_lep else float('nan')):.2f} | outside box: {[n for n, v in inside.items() if not v]}")
json.dump(out, open(sys.argv[1], 'w'), indent=1)
