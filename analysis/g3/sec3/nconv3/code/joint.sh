#!/bin/bash
# the joint numerator-denominator covariance check (review_1110 wifi_joint_cov.py, own copy) on the three published G3X9 fits
A=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/app/output; N=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3
for t in 0 1 2; do
  /mnt/beegfs/bassi/reweighting/env/torch/bin/python -B -u $N/code/wifi_joint_cov.py $A/wifi_G3X9s${t}_basis.npz $A/wifi_G3X9s${t}_fit.npz $N/out/joint/wifi_G3X9s${t}_cov || exit 3
done
