set -eu
# The submission of the paper's G = 3 chain (2026-12-08), run on the cluster in lmx_runs/pythia; it appends each job to
# JOBS.tsv there.
# G = 3 application chain on the final model G3X (trained with 1597 reference events per run, so the export's own
# reference bundle is the 1597-per-run one: REFTAG = TAG), prior of total concentration two, 6000 draws per box.
SB=/cm/shared/apps/slurm/current/bin/sbatch
cd /mnt/beegfs/bassi/reweighting/lmx_runs/pythia
J=JOBS.tsv
P=$($SB --parsable -p gpupreq -N 1 -c 16 --mem=32G --export=ALL,TAGS="G3X9s0 G3X9s1 G3X9s2" app/prep.sbatch)
printf 'lmx_pythia_g3prep\t%s\tgpupreq CPU only, 16 cpus\tapp/prep.sbatch TAGS=G3X9s0-2: reference bundles (export own, 1597/run) and replay checks; convention factors\t-\n' $P >> $J
W0=$($SB --parsable -p h200preq -N 1 -c 24 --mem=48G --dependency=afterok:$P --export=ALL,TAG=G3X9s0 app/wifi.sbatch)
printf 'lmx_pythia_wifi\t%s\th200preq CPU only, 24 cpus\tapp/wifi.sbatch TAG=G3X9s0\tafterok:%s\n' $W0 $P >> $J
for s in 1 2; do
  W=$($SB --parsable -p gpupreq -N 1 -c 12 --mem=40G --dependency=afterok:$P --export=ALL,TAG=G3X9s$s app/wifi.sbatch)
  printf 'lmx_pythia_wifi\t%s\tgpupreq CPU only, 12 cpus\tapp/wifi.sbatch TAG=G3X9s%s\tafterok:%s\n' $W $s $P >> $J
done
O=G3X9s0N6000
R=$($SB --parsable -p h200preq -N 1 -c 24 --mem=220G --dependency=afterok:$W0 --export=ALL,TAG=G3X9s0,OTAG=$O,WORKERS=24 app/chain_rate.sbatch)
printf 'lmx_pythia_rate\t%s\th200preq CPU only, 24 cpus\tchain_rate G3X9s0 (own 1597/run reference) -> output/%s, concentration-two prior\tafterok:%s\n' $R $O $W0 >> $J
for B in full tune tune_sherpa tune_herwig tune_pythia full_sherpa full_herwig full_pythia; do
  E=$($SB --parsable -p h200preq -N 1 -c 24 --mem=220G --dependency=afterok:$W0 --export=ALL,TAG=G3X9s0,OTAG=$O,NDRAW=6000,BOX=$B,WORKERS=24 app/chain_env.sbatch)
  printf 'lmx_pythia_env\t%s\th200preq CPU only, 24 cpus\tchain_env G3X9s0 %s NDRAW 6000 -> output/%s\tafterok:%s\n' $E $B $O $W0 >> $J
done
tail -13 $J | cut -f2,4 | cut -c1-120
