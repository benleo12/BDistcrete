#!/bin/bash
# g3sec3/indepcat: conventional DCTR at the independent points of Table 2 (copies of the indepall scripts, own outputs)
set -euo pipefail
L=/mnt/beegfs/bassi/reweighting/lmx_runs; IA=$L/g3sec3/indepall; IC=$L/g3sec3/indepcat
mkdir -p $IC/{scripts,tasks,results,logs,sets,work_d/output/models,work_d/logs,work_d/cuda-cache}
sed -e "s#^OUT = f'{IA}/f320_nb'#IC = f'{L}/g3sec3/indepcat'; OUT = f'{IC}/f320_nb'#" \
    -e "s#S = f'{IA}/sets'#S = f'{IC}/sets'#" -e "s#d = f'{IA}/run_g3/data_g3indep_f320_nb'#d = f'{IC}/sets/data_g3indep_f320_nb'#" \
    -e "s#f'{IA}/summary_f320_{MODE}.json'#f'{IC}/summary_f320_{MODE}.json'#" $IA/scripts/build_f320.py > $IC/scripts/build_f320.py
diff $IA/scripts/build_f320.py $IC/scripts/build_f320.py || true
M=$(md5sum $L/g3sec3/dctr/code/r2_ladder.py | cut -d' ' -f1)
sed -e "s#^MD5 = '[0-9a-f]*'.*#MD5 = '$M'          \# g3sec3/dctr/code/r2_ladder.py#" $IA/scripts/ladder_pheld.py > $IC/scripts/ladder_pheld.py
W=$IC/work_d
for f in $L/g3sec3/dctr/work/*; do b=$(basename $f); case $b in output|logs|cuda-cache) continue;; esac; ln -sfn $(readlink -f $f) $W/$b; done
ls $W | wc -l
A3="ABC=1"; EF="E_CSV=$L/fresh/designs/stageE_design_v3all_fresh.csv F_CSV=$L/fresh/designs/stageF_design_v3all_fresh.csv"
EP="E_CSV=stageE_design_v3all.csv F_CSV=stageF_design_v3all.csv"; DM=$L/g3sec3/dctr/work/output/models
mod() { case $1 in C2) echo output/models/C_P2augcat2_concat.pt;; [ABC]?) echo output/models/${1:0:1}_P2augfullcat${1:1}_concat.pt;; *) echo output/models/${1:0:1}_P2v3fullcat${1:1}_concat.pt;; esac; }
{
 echo "# truncation at 1.6e5 events, and the control on Table 2's held-out DCTR scores (seed 0)"
 for g in A B C; do echo "KIND=ae OUT=trunc_${g}_cat_s0 STAGE=$g SEED=0 MODEL=$(mod ${g}0) DATA=$L/oos/data/abc_f320_nb ABC=1 TRUNCATE=1"; done
 echo "KIND=ae OUT=trunc_E_cat_s0 STAGE=E SEED=0 MODEL=$(mod E0) DATA=$L/oos/data/v3_f320_nb $EP TRUNCATE=1"
 echo "KIND=ae OUT=ctrl_F_cat_s0 STAGE=F SEED=0 MODEL=$(mod F0) DATA=$L/oos/data/v3_f320_nb $EP"
 echo "KIND=p OUT=ctrl_P_cat_s0 SEED=0 MODEL=$DM/P_PCAT9s0_concat.pt DATA=$L/g3sec3/dctr/work/data_p_f320_nb"
 echo "KIND=mix OUT=ctrl_MIX_cat_s0 SEED=0 MODEL=$DM/MIXG3CAT9s0_concat.pt DATA=$L/g3sec3/dctr/work/data_g3_f320_nb"
} > $IC/tasks/ctrl.txt
{
 echo "# the independent points, runs k1..k4"
 for g in A B C; do for k in 0 1 2; do echo "KIND=ae OUT=indf320_${g}_cat_s$k STAGE=$g SEED=$k MODEL=$(mod $g$k) DATA=$IC/sets/abcind_f320_nb ABC=1 HELD_CSV=$IA/designs/indep_$g.csv"; done; done
 for g in E F; do for k in 0 1 2; do echo "KIND=ae OUT=indf320_${g}_cat_s$k STAGE=$g SEED=$k MODEL=$(mod $g$k) DATA=$IC/sets/v3ind_f320_nb $EF"; done; done
 for k in 0 1 2; do echo "KIND=p OUT=indf320_P_cat_s$k SEED=$k MODEL=$DM/P_PCAT9s${k}_concat.pt DATA=$IC/sets/pind_f320_nb P_HELD_CSV=$L/g3sec3/indep/designs/indep_P.csv"; done
 for k in 0 1 2; do echo "KIND=mix OUT=indf320_MIX_cat_s$k SEED=$k MODEL=$DM/MIXG3CAT9s${k}_concat.pt DATA=$IC/sets/data_g3indep_f320_nb"; done
} > $IC/tasks/indep.txt
wc -l $IC/tasks/*.txt; cat $IC/tasks/*.txt | cut -c1-170
