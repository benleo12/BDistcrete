#!/bin/bash
# the truths of the coverage tests: the 72 independent points (fork C, READY_indep.json) and, as a check of the code,
# the 72 strict points (must equal wifi_coverage_G3X9s*.json truths); nconv3_fresh.py stops after the truth when no fit exists
N=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/nconv3; PY=/mnt/beegfs/bassi/reweighting/env/torch/bin/python
FRESH_TAG=fresh FRESH_DATA=/mnt/beegfs/bassi/reweighting/lmx_runs/g3sec3/indep/run/data_g3indep_h400_nb $PY -B -u $N/code/nconv3_fresh.py NONE || exit 3
FRESH_TAG=strict FRESH_DATA=/mnt/beegfs/bassi/reweighting/lmx_runs/pythia/run/data_g3_f320_nb $PY -B -u $N/code/nconv3_fresh.py NONE || exit 3
