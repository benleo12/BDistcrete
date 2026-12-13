#!/bin/bash
# g3sec3/dctr: the smoke training A of test_mapcache.sh without the cache, with the code before the cache (code/) and
# with the new code (code_test/), both on the CPU (CUDA_VISIBLE_DEVICES empty), in one job: the widths must be equal
D=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr; cd $D/jobs
export CUDA_VISIBLE_DEVICES=
/mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -c "import torch, sys; sys.exit(0 if torch.cuda.device_count() == 0 else 1)" || { echo "a GPU is visible to this CPU-only job: stop"; exit 3; }
for c in code code_test; do sed -e "s|^run A; say A \$?; WA=\$(width A)|run A; say A \$?; WA=\$(width A); echo \"WIDTH $c \$WA\"; rm -rf output/models/*\${T}* output/train_\${T}*.json \$L/map_*; exit 0|" test_mapcache.sh > /tmp/t_$c_$SLURM_JOB_ID.sh; CODE=$D/$c bash /tmp/t_$c_$SLURM_JOB_ID.sh | grep -E "WIDTH|device"; rm -f /tmp/t_$c_$SLURM_JOB_ID.sh; done
