#!/bin/bash
#SBATCH -p amdpreq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:30:00
#SBATCH -J lmx_pythia_test
#SBATCH -o /mnt/beegfs/bassi/reweighting/lmx_runs/pythia/logs/testamd_%j.out
# Nov 29: can an amdpreq node run the Pythia chain? Local disk, beegfs, the build python (env/torch), cvmfsexec +
# the EL9 container, the pythia8/pyHepMC3 precheck of gen_pass_p.sh, and one short run (500 events, first line of
# tasks/redo_1129.txt) written to node-local folders only and removed at the end.
P=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia; R=/mnt/beegfs/bassi/reweighting
echo "$(date) $(hostname) $(nproc) cores, $(free -g | awk '/Mem/{print $2}') GB"
LB=/local1; { [ -d $LB ] && [ -w $LB ]; } && echo "local1 ok: $(df -h $LB | tail -1)" || { echo "no /local1, using /tmp: $(df -h /tmp | tail -1)"; LB=/tmp; }
T=$LB/${USER}_lmxpythia_test_$SLURM_JOB_ID; trap 'rm -rf "$T"' EXIT; mkdir -p $T/d $T/dn
ls $P/tasks/redo_1129.txt >/dev/null && echo "beegfs ok"
$R/env/torch/bin/python -c "import numpy, torch; print('build python ok: numpy', numpy.__version__, 'torch', torch.__version__)"
rsync -a --exclude mnt $R/tools/cvmfsexec/ $T/cvmfsexec/
source /etc/profile.d/modules.sh; module load apptainer && echo "apptainer $(apptainer --version)"
read rid k a1 a2 a3 a4 a5 a6 a7 a8 ev < <(head -1 $P/tasks/redo_1129.txt)
cat > $T/inner.sh <<INNER
source $P/scripts/pythia_env.sh && python3 -c "import pythia8, pyHepMC3; print('pythia8 import ok', pythia8.__file__)" || exit 7
GEN_SEED=$((rid + 9000000)) STAGEP_BASE=$T/b STAGEP_DATA=$T/d STAGEP_DATA_NB=$T/dn bash $P/scripts/gen_stageP.sh $rid $a1 $a2 $a3 $a4 $a5 $a6 $a7 $a8 500 || exit 8
echo "shapes lines \$(wc -l < $T/dn/shapes_run_$rid.csv) (want 501); npz \$(du -h $T/d/particles_full_$rid.npz | cut -f1)"
INNER
t0=$(date +%s)
$T/cvmfsexec/cvmfsexec sft.cern.ch -- apptainer exec --cleanenv -B /cvmfs -B $R -B $LB $R/containers/almalinux9.sif bash $T/inner.sh 2>&1 | grep -v '^CernVM-FS'
echo "rc ${PIPESTATUS[0]} in $(( $(date +%s) - t0 )) s"
echo "TEST DONE $(date)"
