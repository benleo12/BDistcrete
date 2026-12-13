#!/bin/bash
#SBATCH -t 12:00:00
#SBATCH -J lmx_g3_indscore
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep/logs/score_%A_%a.out
# Score the three-generator networks G3X9s0-2 (lmx_runs/pythia, read only) on a test set of this folder, with the
# settings of their own scorings (lmx_runs/pythia/scripts/train_p.sbatch, MODE=g3: K 48, 4 members, REF_TOTAL 1725000,
# kappa = 1, photon-free observables, light path), and dump the per-point controls (INDEP_DUMP_CTRL, the one addition
# of run/r2_ladder.py). One array element = one line of tasks/score.txt: NAME SEED DATA. CPU or GPU, whichever runs.
#   sbatch -p gpupreq,amdpreq,preq -c 16 --mem=120G --array=0 scripts/score.sbatch
set -uo pipefail
G=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep; W=$G/run; cd $W || exit 2
PM=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run/output/models
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
read -r NAME SEED DATA <<< "$(grep -v '^#' $G/tasks/score.txt | sed -n "$(( ${SLURM_ARRAY_TASK_ID:-0} + 1 ))p")"
: "${NAME:?}" "${SEED:?}" "${DATA:?}"
OUT=output/score_$NAME.json; [ -s "$OUT" ] && { echo "$OUT exists"; exit 0; }
unset $(compgen -e | grep -E '^(LADDER_|DM_|ARCH_|INDEP_)|^STAGE._(DATA|CSV)$|^STAGED_OUT$')
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} BEAM_PHOTONS=remove LADDER_FAST_HIST=1
export CUDA_CACHE_PATH=$W/cuda-cache
export LADDER_ENS=4 LADDER_K=48 LADDER_STEPS=648000 LADDER_SEED_OFFSET=$((SEED*1000)) LADDER_CKPT_EVERY=6000
export LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1 LADDER_GPU_FETCH=1
export LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1 DM_REF_TOTAL=1725000
export LADDER_HEAD_KIND=geometric3 LADDER_TARGET_PURE=1 LADDER_EMB_STORE=a
export LADDER_SCORE_FROM=$PM/MIXG3X9s${SEED}_trunk.pt LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1 LADDER_TRAINED_RESULT=
export INDEP_DUMP_CTRL=output/ctrl_$NAME.json
JOB=${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0}
export LADDER_MMAP_DIR=/dev/shm/bassi_mmap_lmxg3ind_${JOB}; trap 'rm -rf $LADDER_MMAP_DIR' EXIT; rm -rf $LADDER_MMAP_DIR
export DM_DATA=$DATA DM_TAG=MIXsc${NAME} STAGED_OUT=$OUT.tmp
echo "=== $NAME: G3X9s$SEED on $DATA ($(readlink -f $DATA)) on $(hostname) $(date), $(nvidia-smi -L 2>/dev/null | head -1)"
"$PY" -B -u stage_mixture.py || { echo "SCORE FAILED $NAME"; exit 3; }
mv "$OUT.tmp" "$OUT"; echo "SCORE DONE $NAME $(date)"
