import json, os, glob
R='/mnt/beegfs/bassi/reweighting/lmx_runs'
F=f'{R}/oos/farm_fresh/output'
def load(p):
    d=json.load(open(p)); return d if 'master' in d else list(d.values())[0]
for p in sorted(glob.glob(f'{R}/resel/rescore/results/*.json')):
    n=os.path.basename(p); new=load(p)
    cands=[f'{F}/{n}', f'{F}/oos/{n}', f'{R}/fresh/output/{n}', f'{R}/maxent_code/output/{n}', f'{R}/maxent_code/output/oos/{n}']
    old=[c for c in cands if os.path.exists(c)]
    o=load(old[0]) if old else None
    print(n, 'new master %.4f' % new['master'], ('old %.4f (%s)' % (o['master'], old[0].replace(R+'/',''))) if o else 'no old',
          'step', new.get('best_step'))
