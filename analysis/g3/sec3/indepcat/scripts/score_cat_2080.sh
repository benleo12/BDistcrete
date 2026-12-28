#!/bin/bash
# One scoring of a conventional DCTR network at calibration constant 1, result in indepcat/results/<OUT>.json.
# KIND=ae: score_oos.sh / score_ind.sh (maxent_code's r2_ladder.py) with the concat head; TRUNCATE=1 adds the truncation test.
# KIND=p, mix: the scoring block of g3sec3/dctr/jobs/g3dctr_body.sh (dctr/code), P_HELD_CSV through ladder_pheld.py.
set -uo pipefail
LL=/mnt/beegfs/bassi/reweighting/lmx_runs; IC=$LL/g3sec3/indepcat
unset $(compgen -e | grep -E '^(LADDER_|DM_|ARCH_)|^STAGE._(DATA|CSV)$|^(STAGED_OUT|PHOTON_FREE_DIR_RE|BEAM_PHOTONS_ALLOW_MIXED|TORCH_PY)$')
: "${KIND:?}" "${OUT:?}" "${SEED:?}" "${MODEL:?}" "${DATA:?}"
NAME=$OUT; RES=$IC/results/$NAME.json; [ -s "$RES" ] && { echo "=== $NAME exists"; exit 0; }
LK=$IC/results/.lock_$NAME; me=${SLURM_JOB_ID:-x}; S=/cm/shared/apps/slurm/current/bin
if ! (set -C; echo $me > $LK) 2>/dev/null; then o=$(cat $LK); [ "$o" != "$me" ] && $S/squeue -h -j $o -t R 2>/dev/null | grep -q . && { echo "=== $NAME is running in job $o"; exit 0; }; echo $me > $LK; fi
PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python; JOB=${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0}_$$
$PY -B -c 'import torch,sys; ok=torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name(0) if ok else "none"); sys.exit(0 if ok else 3)' || { [ "${ALLOW_CPU:-}" = 1 ] || { echo "NO GPU"; exit 3; }; }
if [ $KIND = ae ]; then
  export MAXENT_DIR=$LL/maxent_code; source $MAXENT_DIR/symmetry/rerun/common_lmx.sh || exit 2
  need_nb "$DATA" || exit 2; need_file "$MODEL" || exit 2; export CUDA_CACHE_PATH=$MAXENT_DIR/cuda-cache
else
  cd $IC/work_d || exit 2; export PYTHONPATH=$IC/work_d PYTHONDONTWRITEBYTECODE=1 BEAM_PHOTONS=remove LADDER_FAST_HIST=1 CUDA_CACHE_PATH=$IC/work_d/cuda-cache
  case "$(realpath $DATA)" in *_nb) ;; *) echo "not photon-free"; exit 2;; esac
fi
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12} LADDER_ENS=4 LADDER_K=48 LADDER_STEPS=324000 LADDER_SEED_OFFSET=$((SEED*1000))
export LADDER_ACT=silu LADDER_EMB_SCALE=auto LADDER_LR=1e-3 LADDER_LOWMEM=1 LADDER_MMAP=1
export LADDER_FIT_FRAC=0.2 LADDER_BOOTSTRAP=1 LADDER_DEAD=report LADDER_REVIVE=1
export LADDER_SCORE_FROM=$MODEL LADDER_SCORE_T=1.0 LADDER_SCORE_LIGHT=1 LADDER_TRAINED_RESULT= LADDER_TRUNCATE=${TRUNCATE:-} LADDER_DUMP_WEIGHTS= LADDER_LOGIT_CACHE=
F=$(df -P -BG /local1 2>/dev/null | awk 'NR==2{gsub("G","",$4);print $4}'); LOC=/local1/bassi/${SLURM_JOB_ID:-x}
if [ -d "$LOC" ] && [ -w "$LOC" ] && [ "${F:-0}" -ge 160 ]; then MD=$LOC/mmap_$NAME; else MD=/dev/shm/bassi_mmap_lmxcat_$JOB; fi
export LADDER_MMAP_DIR=$MD; trap 'rm -rf $MD' EXIT; rm -rf $MD
echo "=== $NAME kind $KIND model $(realpath $MODEL) data $(realpath $DATA) map $MD on $(hostname) $(date)"
case $KIND in
 ae) export LADDER_HEAD_KIND=concat LADDER_STAGES=$STAGE LADDER_SUFFIX=_catsc$JOB LADDER_OUT=$RES.tmp
     export STAGEA_DATA=$DATA STAGEB_DATA=$DATA STAGEC_DATA=$DATA STAGEE_DATA=$DATA STAGEF_DATA=$DATA
     export STAGEE_CSV=${E_CSV:-stageE_design.csv} STAGEF_CSV=${F_CSV:-stageF_design_aug.csv}
     [ "${ABC:-}" = 1 ] && export LADDER_ABC_DESIGN=$R/gen/designs
     [ -n "${HELD_CSV:-}" ] && export LADDER_HELD_CSV=$HELD_CSV
     $PY -B -u $IC/scripts/r2_cpuref.py ;;
 p)  export LADDER_CKPT_EVERY=6000 LADDER_GPU_FETCH=1 LADDER_HEAD_KIND=concat LADDER_STAGES=P STAGEP_CSV=stageP_design.csv
     export ARCH_TIME=1 ARCH_NO_REF=1 STAGEP_DATA=$DATA LADDER_SUFFIX=_catsc$JOB LADDER_OUT=$RES.tmp
     [ -n "${P_HELD_CSV:-}" ] && export P_HELD_CSV
     $PY -B -u $IC/scripts/ladder_pheld_cpuref.py ;;
 mix) export LADDER_STEPS=648000 LADDER_CKPT_EVERY=6000 LADDER_GPU_FETCH=1 LADDER_HEAD_KIND=concat_geometric3 DM_REF_TOTAL=1725000
     export LADDER_TARGET_PURE=1 LADDER_EMB_STORE=a ARCH_TIME=1 ARCH_NO_REF=1 DM_DATA=$DATA DM_TAG=MIXcatsc$JOB STAGED_OUT=$RES.tmp
     $PY -B -u stage_mixture.py ;;
esac || { echo "SCORE FAILED $NAME"; exit 3; }
mv $RES.tmp $RES; echo "SCORE DONE $NAME $(date)"
