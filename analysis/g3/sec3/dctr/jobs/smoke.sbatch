#!/bin/bash
#SBATCH -p preq,amdpreq
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 3:00:00
#SBATCH -J lmx_g3_dctr_smoke
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr/logs/%x_%j.out
# g3sec3/dctr smoke test of all four heads (concat_geometric3, concat_late_geometric3, geometric3, and concat on
# stage P) through jobs/smoke_one.sh, on CPU or GPU, whichever the job has. train_g3dctr.sbatch runs the same test for
# its own head before a fresh training, so this job is only a fallback.
set -uo pipefail
# CPU only: no GPU may be visible (a GPU node of a CPU partition can hand one over); checked before any other python
export CUDA_VISIBLE_DEVICES=
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -c "import torch, sys; sys.exit(0 if torch.cuda.device_count() == 0 else 1)" \
  || { echo "a GPU is visible to this CPU-only job: stop"; exit 3; }
D=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
MAP=/tmp/bassi_mmap_g3dctr_smoke_${SLURM_JOB_ID:-x}; trap "rm -rf $MAP*" EXIT
rc=0
for MODE in ${MODES:-g3cat g3late g3fac pcat}; do
  bash $D/jobs/smoke_one.sh $MODE "" ${MAP}_$MODE || rc=1
done
echo "SMOKE $([ $rc = 0 ] && echo OK || echo FAILED) $(date)"
