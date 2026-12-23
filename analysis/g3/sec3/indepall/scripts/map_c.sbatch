#!/bin/bash
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --mem=160G
#SBATCH -t 8:00:00
#SBATCH -J lmx_ind_mapc
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indepall/logs/%x_%j.out
# Fig. 3 in Table 2's convention: eval_valid.py of RUN (lmx_runs/maxent_code, read only) for the three Stage C networks of
# Table 2 (C_P2augfullfac0, C_P2augfullfac1, C_P2augfac2), each at the 12 independent points (runs k1..k4, f320_nb) and
# the 5 held-out points (Table 2's strict set oos/data/abc_f320_nb), report halves (1.6e5 events), with the x_p spectrum
# and the joint (1-T, mult) test; and xp_null.py on the strict held-out runs. As symmetry/rerun/stagec_lmx.sbatch
# (photon-free observables, the refreshed reference bundle of C_P2augfullfac0 with the particles of the published one)
# except: the work folder work_c (nothing is written in RUN), the data, and the temperature. Table 2 scores every network
# at T = 1 (the refits in RUN/output/temperature are 1.0 for all three); eval_valid takes T from the export, which must
# carry the refit (T_DIR): C_P2augfullfac0 (refreshed, 1.0) and C_P2augfac2 (1.0) are linked, C_P2augfullfac1 carries
# its trained 1.05, so work_c holds a copy of its export with temperature 1.0 (apply_T.py's rule; scratch).
# The three networks share the reference: the same 283 training runs and 3,396,000 reference events (checked here on
# the export shapes; post_map.py checks that each network's anchor widths equal its Table 2 strict per-point widths).
#   sbatch -p preq,amdpreq scripts/map_c.sbatch
set -uo pipefail
L=/mnt/beegfs/bassi/reweighting/lmx_runs; RUN=$L/maxent_code; IA=$L/g3sec3/indepall; W=$IA/work_c
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
mkdir -p $W/output/models $W/output/temperature $W/output/pobs $W/logs; cd $W || exit 2
unset $(compgen -e | grep -E '^(LADDER_|DM_|VALID_|XP_|SM_)')
export PYTHONDONTWRITEBYTECODE=1 BEAM_PHOTONS=remove T_DIR=output/temperature POBS_DIR=output/pobs MAXENT_DIR=$RUN OMP_NUM_THREADS=16
NETS="C_P2augfullfac0 C_P2augfullfac1 C_P2augfac2"
for t in $NETS; do cp $RUN/output/temperature/$t.json output/temperature/; done
for t in C_P2augfullfac0 C_P2augfac2; do ln -sfn $(readlink -f $RUN/output/models/${t}_cond.npz) output/models/${t}_cond.npz; done
[ -s output/models/C_P2augfullfac1_cond.npz ] || "$PY" -B - <<'PY' || { echo "EXPORT COPY FAILED"; exit 3; }
import json, os, numpy as np
src = os.path.realpath('/mnt/beegfs/bassi/reweighting/lmx_runs/maxent_code/output/models/C_P2augfullfac1_cond.npz')
z = np.load(src); d = {k: z[k] for k in z.files}
T = json.load(open('output/temperature/C_P2augfullfac1.json'))['T']; assert T == 1.0
d.update(temperature_original=d['temperature'], temperature=np.float64(T),
         temperature_recal_source=np.str_('lmx_runs/maxent_code/output/temperature/C_P2augfullfac1.json (Table 2 at T = 1)'),
         temperature_recal_from=np.str_(src))
np.savez_compressed('output/models/C_P2augfullfac1_cond.tmp.npz', **d)
os.replace('output/models/C_P2augfullfac1_cond.tmp.npz', 'output/models/C_P2augfullfac1_cond.npz')
print('C_P2augfullfac1 export copied with T', T, 'from', float(z['temperature']))
PY
"$PY" -B - $NETS <<'PY' || { echo "EXPORT CHECK FAILED"; exit 3; }
import sys, json, zipfile, numpy as np
from numpy.lib import format as F
def shape(p, key):
    with zipfile.ZipFile(p).open(key + '.npy') as f:
        v = F.read_magic(f); return F._read_array_header(f, v)[0]
tr = None
for t in sys.argv[1:]:
    p = f'output/models/{t}_cond.npz'; z = np.load(p)
    assert float(z['temperature']) == json.load(open(f'output/temperature/{t}.json'))['T'] == 1.0, t
    r = list(z['train_rids']); tr = tr or r; assert r == tr, t
    print(t, 'T', float(z['temperature']), 'AE', shape(p, 'AE'), 'train runs', len(r))
PY
REF=$RUN/output/models/C_P2augfullfac0_ref.npz; PUBREF=$RUN/output/published/models/C_P2augfullfac0_ref.npz
PIDS=()
for t in $NETS; do
  ( VALID_MODEL=$t VALID_DATA=$L/oos/data/abc_f320_nb VALID_BLIND_DATA=$IA/f320_nb VALID_HALF=report \
    VALID_OUT=output/valid_map_${t}_f320.json VALID_REF=$REF VALID_REF_PARTICLES=$PUBREF VALID_REF_ORIG=$PUBREF \
    "$PY" -B -u $RUN/eval_valid.py ) > logs/map_${t}_${SLURM_JOB_ID:-x}.log 2>&1 &
  PIDS+=($!)
done
( XP_NULL_OUT=output/xp_null_f320.json "$PY" -B -u $RUN/xp_null.py $L/oos/data/abc_f320_nb ) > logs/xpnull_${SLURM_JOB_ID:-x}.log 2>&1 &
PIDS+=($!)
FAIL=0; for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
tail -n 2 logs/*_${SLURM_JOB_ID:-x}.log
echo "MAP C DONE (failures: $FAIL) $(date)"; exit $FAIL
