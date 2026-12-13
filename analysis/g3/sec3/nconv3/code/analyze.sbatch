#!/bin/bash
#SBATCH -p h200preq
#SBATCH --gres=gpu:h200:1
#SBATCH -c 16
#SBATCH --mem=300G
#SBATCH -t 0-14:00:00
#SBATCH -J lmx_g3_ncva
#SBATCH --requeue
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3/logs/%x_%j.out
# g3sec3/nconv3: nconv3_analyze.py on SPECS (jsonl) -> OUTD; specs already written are skipped, so a requeue resumes.
#   sbatch --export=ALL,SPECS=specs/wave1.jsonl,OUTD=out/an code/analyze.sbatch
set -uo pipefail
N=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3
: "${SPECS:?}" "${OUTD:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} BEAM_PHOTONS=remove
export CUDA_CACHE_PATH=$N/train/cuda-cache
echo "=== nconv3_analyze $SPECS -> $OUTD on $(hostname) job ${SLURM_JOB_ID:-x} restart ${SLURM_RESTART_COUNT:-0} $(date)"
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -c "import torch, sys; ok = torch.cuda.is_available(); print(\"GPU:\", torch.cuda.get_device_name(0) if ok else \"none\"); sys.exit(0 if ok else 3)" || exit 3
if [ -n "${TEST_SPECS:-}" ]; then
  echo "=== test run (NCONV_TEST=2) $TEST_SPECS"
  NCONV_TEST=2 /mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u $N/code/nconv3_analyze.py $N/$TEST_SPECS $N/out/test || { echo "TEST FAILED"; exit 3; }
fi
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u $N/code/nconv3_analyze.py $N/$SPECS $N/$OUTD
echo "=== done rc=$? $(date)"
