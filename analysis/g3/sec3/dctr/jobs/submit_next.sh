#!/bin/bash
# g3sec3/dctr: submit the next trainings of jobs/next.txt (one "NAME MODE SEED STEPS [VAR=value ...]" per line, in order)
# while fewer than 6 of our GPU jobs (lmx_g3_dctr*) are pending or running; each submitted line is removed from the
# file and logged in JOBS.tsv.
S=/cm/shared/apps/slurm/current/bin; D=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/dctr; cd $D/jobs || exit 2
while [ -s next.txt ]; do
  n=$($S/squeue -u bassi -h -o "%j %P" | grep "^lmx_g3_dctr" | grep -c h200preq)
  [ "$n" -ge 6 ] && { echo "$n GPU jobs: nothing submitted"; break; }
  read -r NAME MODE SEED STEPS EXTRA < next.txt
  X=""; for kv in $EXTRA; do X="$X,$kv"; done
  j=$($S/sbatch --parsable --export=ALL,NAME=$NAME,MODE=$MODE,SEED=$SEED,STEPS=$STEPS$X train_g3dctr.sbatch) || { echo "sbatch failed for $NAME"; break; }
  printf "$j\t$NAME\t$MODE\t$SEED\t$STEPS\th200preq\t$(date +%F_%H:%M)\t${EXTRA:-recipe}\n" >> $D/JOBS.tsv
  echo "submitted $NAME as $j"; sed -i 1d next.txt
done
