# Independent points for every stage of Table 1

Closure width (mean over points of the mean over the stage's photon-free observables, divided by B, calibration constant 1); mean (sd) over three trainings.

| stage | indep. points | independent | held-out, 5 runs | Table 2 strict | uniform, indep. |
|---|---|---|---|---|---|
| A | 12 | 1.068 (0.011) | 1.165 (0.016) | 1.115 (0.020) | 5.78 |
| B | 12 | 1.198 (0.047) | 1.195 (0.012) | 1.196 (0.011) | 12.83 |
| C | 12 | 1.154 (0.072) | 1.078 (0.067) | 1.094 (0.058) | 7.10 |
| D | 24 | 1.123 (0.018) | 1.062 (0.014) | 1.035 (0.018) | 12.21 |
| E | 24 | 1.244 (0.030) | 1.191 (0.011) | 1.124 (0.004) | 15.72 |
| P | 24 | 1.083 (0.021) | 1.058 (0.010) | 1.075 (0.003) | 11.16 |

Per observable at the independent points (mean over trainings):

| stage | 1_minus_thrust | mult_total | B_total | rho_heavy | nbaryon | strange |
|---|---|---|---|---|---|---|
| A | 1.060 | 1.091 | 1.009 | 1.113 | - | - |
| B | 0.988 | 1.062 | 1.013 | 0.967 | 1.959 | - |
| C | 1.119 | 1.050 | 1.039 | 1.075 | 1.593 | 1.046 |
| D | 1.046 | 1.020 | 1.085 | 1.054 | 1.514 | 1.017 |
| E | 1.217 | 1.055 | 1.194 | 1.200 | 1.776 | 1.020 |
| P | 1.062 | 1.048 | 1.073 | 1.055 | 1.238 | 1.019 |

Stage C in the paper (Sec. 3.4): 12 points, k = 0 report half, 4e4, seed 0: 1.052; per observable 1_minus_thrust 1.03, mult_total 1.00, B_total 1.04, rho_heavy 1.06, nbaryon 1.17, strange 1.00

Mixture (g3sec3/indep/results.json): IndepMixFac 1.20, IndepHeldMixFac 1.14, IndepSpreadMixFac 1.17, IndepInnerMixFac 1.03, IndepUniNew 13.4, IndepUniInner 10.0, IndepNewSherpa 1.12, IndepHeldSherpa 1.08, IndepNewHerwig 1.33, IndepHeldHerwig 1.21, IndepNewPythia 1.14, IndepHeldPythia 1.12, IndepSpreadMixFacSH 1.20, IndepHeldSelPercent 9.1

## Controls (raw widths)

- ctrl_A_fac_s0: REPRODUCED, 6 points, largest difference 0.00e+00
- ctrl_B_fac_s1: REPRODUCED, 5 points, largest difference 3.18e-04
- ctrl_E_fac_s0: REPRODUCED, 24 points, largest difference 2.98e-04
- ctrl_P_fac_s0: REPRODUCED, 24 points, largest difference 9.06e-04
- ctrl_C_fac_s0_blindk0: REPRODUCED, 12 points, largest difference 6.10e-04
- ind_E_fac_s0_vs_fresh: REPRODUCED, 24 points, largest difference 1.09e-03
- ind_E_fac_s1_vs_fresh: REPRODUCED, 24 points, largest difference 0.00e+00
- ind_E_fac_s2_vs_fresh: REPRODUCED, 24 points, largest difference 0.00e+00
- ind_F_fac_s0_vs_fresh: REPRODUCED, 24 points, largest difference 0.00e+00
- ind_F_fac_s1_vs_fresh: REPRODUCED, 24 points, largest difference 0.00e+00
- ind_F_fac_s2_vs_fresh: REPRODUCED, 24 points, largest difference 0.00e+00
