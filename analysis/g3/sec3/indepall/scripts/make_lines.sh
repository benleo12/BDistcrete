#!/bin/bash
# The scoring lines of indepall (tasks/lines_*.txt). Networks: those of Table 2's strict factorized rows, three
# seeds each, at the checkpoints the paper uses (the photon-free selection of analysis/resel moved B s1, B s2 and
# E s0, whose retrained networks are in resel/work; analysis/stats/farm_resel/REPOINTED.txt):
#   A  A_P2augfullfac{0,1,2}             B  B_P2augfac0, resel B_P2augfac{1,2}      C  C_P2augfullfac{0,1}, C_P2augfac2
#   D (code E)  resel E_P2v3fullfac0, E_P2v3fullfac{1,2}       E (code F)  F_P2v3fullfac{0,1,2}
#   P  P_PS9s{0,1,2} (lmx_runs/pythia)
# Tests: ind = the independent points (A, B, C: designs/indep_*.csv in sets/abcind_h400_nb; D, E: the 24 + 24 of
# lmx_runs/fresh; P: the 24 of g3sec3/indep in sets/pind_h400_nb, through ladder_pheld.py), held = the stage's own held-out points with all
# five runs (4e5 events, as the strict set the mixture's independent test of Sec. 3.4 compares with).
# Both report on a random half of each comparison run (2e5 events), at calibration constant 1.
# Controls (lines_ctrl*.txt): each must reproduce a published result (collect_ind.py compares).
set -euo pipefail
R=/mnt/beegfs/bassi/reweighting; L=$R/lmx_runs; IA=$L/g3sec3/indepall; RS=$L/resel/work/output/models; PM=$L/pythia/run/output/models
mkdir -p $IA/tasks
declare -A M
M[A0]=output/models/A_P2augfullfac0_trunk.pt; M[A1]=output/models/A_P2augfullfac1_trunk.pt; M[A2]=output/models/A_P2augfullfac2_trunk.pt
M[B0]=output/models/B_P2augfac0_trunk.pt; M[B1]=$RS/B_P2augfac1_trunk.pt; M[B2]=$RS/B_P2augfac2_trunk.pt
M[C0]=output/models/C_P2augfullfac0_trunk.pt; M[C1]=output/models/C_P2augfullfac1_trunk.pt; M[C2]=output/models/C_P2augfac2_trunk.pt
M[E0]=$RS/E_P2v3fullfac0_trunk.pt; M[E1]=output/models/E_P2v3fullfac1_trunk.pt; M[E2]=output/models/E_P2v3fullfac2_trunk.pt
M[F0]=output/models/F_P2v3fullfac0_trunk.pt; M[F1]=output/models/F_P2v3fullfac1_trunk.pt; M[F2]=output/models/F_P2v3fullfac2_trunk.pt
EF_PROD="E_CSV=stageE_design_v3all.csv F_CSV=stageF_design_v3all.csv"
EF_FRESH="E_CSV=$L/fresh/designs/stageE_design_v3all_fresh.csv F_CSV=$L/fresh/designs/stageF_design_v3all_fresh.csv"
{
  echo "# controls on the published test sets (calibration constant 1), each against its published result"
  echo "OUT=ctrl_A_fac_s0.json STAGE=A NET=fac SEED=0 K=48 MODEL=${M[A0]} DATA=$L/oos/data/abc_f320_nb ABC=1"
  echo "OUT=ctrl_B_fac_s1.json STAGE=B NET=fac SEED=1 K=48 MODEL=${M[B1]} DATA=$L/oos/data/abc_f320_nb ABC=1"
  echo "OUT=ctrl_E_fac_s0.json STAGE=E NET=fac SEED=0 K=48 MODEL=${M[E0]} DATA=$L/oos/data/v3_f320_nb $EF_PROD"
  echo "OUT=ctrl_C_fac_s0_blindk0.json STAGE=C NET=fac SEED=0 K=48 MODEL=${M[C0]} DATA=$IA/sets/abcblind_k0_nb ABC=1 HELD_CSV=$IA/designs/indep_C.csv"
} > $IA/tasks/lines_ctrl.txt
{
  echo "# D and E (code E, F): independent points of lmx_runs/fresh and the held-out points, all five runs"
  for g in E F; do for k in 0 1 2; do
    echo "OUT=ind_${g}_fac_s$k.json STAGE=$g NET=fac SEED=$k K=48 MODEL=${M[$g$k]} DATA=$L/fresh/data_stagePURE17_v3fresh_h400_nb $EF_FRESH"
    echo "OUT=held_${g}_fac_s$k.json STAGE=$g NET=fac SEED=$k K=48 MODEL=${M[$g$k]} DATA=$L/maxent_code/data_stagePURE17_v3_h400 $EF_PROD"
  done; done
} > $IA/tasks/lines_ef.txt
{
  echo "# A, B and C: the independent points (sets/abcind_h400_nb) and the held-out points, all five runs"
  for g in A B C; do for k in 0 1 2; do
    echo "OUT=ind_${g}_fac_s$k.json STAGE=$g NET=fac SEED=$k K=48 MODEL=${M[$g$k]} DATA=$IA/sets/abcind_h400_nb ABC=1 HELD_CSV=$IA/designs/indep_$g.csv"
    echo "OUT=held_${g}_fac_s$k.json STAGE=$g NET=fac SEED=$k K=48 MODEL=${M[$g$k]} DATA=$R/maxent_code/data_abc_h400_nb ABC=1"
  done; done
} > $IA/tasks/lines_abc.txt
{
  echo "# Stage P (score_p_ind.sh, one GPU): control on the published strict set, then independent and held-out points"
  echo "OUT=ctrl_P_fac_s0.json SEED=0 MODEL=$PM/P_PS9s0_trunk.pt DATA=$L/pythia/run/data_p_f320_nb"
  for k in 0 1 2; do
    echo "OUT=ind_P_fac_s$k.json SEED=$k MODEL=$PM/P_PS9s${k}_trunk.pt DATA=$IA/sets/pind_h400_nb P_HELD_CSV=$L/g3sec3/indep/designs/indep_P.csv"
    echo "OUT=held_P_fac_s$k.json SEED=$k MODEL=$PM/P_PS9s${k}_trunk.pt DATA=$IA/sets/pheld_h400_nb"
  done
} > $IA/tasks/lines_p.txt
# Table 2's convention (Dec 23): runs k = 1..4 of the independent points (build_f320.py), 1.6e5 report events
{
  echo "# A to E at the independent points, runs k1..k4 (sets/abcind_f320_nb, sets/v3ind_f320_nb), as Table 2's strict test"
  for g in A B C; do for k in 0 1 2; do
    echo "OUT=indf320_${g}_fac_s$k.json STAGE=$g NET=fac SEED=$k K=48 MODEL=${M[$g$k]} DATA=$IA/sets/abcind_f320_nb ABC=1 HELD_CSV=$IA/designs/indep_$g.csv"
  done; done
  for g in E F; do for k in 0 1 2; do
    echo "OUT=indf320_${g}_fac_s$k.json STAGE=$g NET=fac SEED=$k K=48 MODEL=${M[$g$k]} DATA=$IA/sets/v3ind_f320_nb $EF_FRESH"
  done; done
} > $IA/tasks/lines_f320.txt
{
  echo "# Stage P at the independent points, runs k1..k4 (score_p_ind.sh)"
  for k in 0 1 2; do
    echo "OUT=indf320_P_fac_s$k.json SEED=$k MODEL=$PM/P_PS9s${k}_trunk.pt DATA=$IA/sets/pind_f320_nb P_HELD_CSV=$L/g3sec3/indep/designs/indep_P.csv"
  done
} > $IA/tasks/lines_f320_p.txt
wc -l $IA/tasks/lines_*.txt
