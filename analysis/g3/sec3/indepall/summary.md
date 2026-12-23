# Independent points for every row of Table 1, in Table 2's convention

Runs k1..k4 of every point (1.6e5 report events), T = 1, widths divided by B, mean (sd) over the three networks of each row. Table 2 strict recomputed from its files with the same code.

| row | points | independent | Table 2 strict (held-out) | uniform, independent | uniform, Table 2 |
|---|---|---|---|---|---|
| A | 12 | 1.130 (0.007) | 1.115 (0.020) | 5.4 | 5.3 |
| B | 12 | 1.195 (0.028) | 1.196 (0.011) | 11.7 | 10.8 |
| C | 12 | 1.106 (0.070) | 1.094 (0.058) | 6.4 | 6.4 |
| D | 24 | 1.103 (0.005) | 1.035 (0.018) | 11.0 | 10.3 |
| E | 24 | 1.191 (0.020) | 1.124 (0.004) | 14.1 | 12.2 |
| P | 24 | 1.079 (0.017) | 1.075 (0.003) | 10.1 | 10.9 |
| Mix | 72 | 1.167 (0.019) | 1.120 (0.020) | 12.2 | 11.5 |

Per observable at the independent points:

| row | 1_minus_thrust | mult_total | B_total | rho_heavy | nbaryon | strange |
|---|---|---|---|---|---|---|
| A | 1.186 | 1.097 | 1.051 | 1.186 | - | - |
| B | 1.020 | 1.029 | 0.995 | 1.097 | 1.835 | - |
| C | 0.995 | 1.023 | 1.053 | 1.080 | 1.441 | 1.041 |
| D | 1.044 | 1.018 | 1.049 | 1.104 | 1.384 | 1.020 |
| E | 1.184 | 1.056 | 1.182 | 1.122 | 1.594 | 1.008 |
| P | 1.032 | 1.029 | 1.042 | 1.082 | 1.264 | 1.028 |
| Mix | 1.138 | 1.059 | 1.155 | 1.160 | 1.455 | 1.036 |

## Mixture (Sec. 3.4)

| macro | value |
|---|---|
| IndepMixFac | 1.17 |
| IndepHeldMixFac | 1.12 |
| IndepSpreadMixFac | 1.14 |
| IndepInnerMixFac | 1.04 |
| IndepSpreadMixFacSH | 1.17 |
| IndepUniNew | 12.2 |
| IndepUniInner | 9.1 |
| IndepNewSherpa | 1.11 |
| IndepHeldSherpa | 1.06 |
| IndepNewHerwig | 1.27 |
| IndepHeldHerwig | 1.18 |
| IndepNewPythia | 1.12 |
| IndepHeldPythia | 1.11 |

Selection events in the held-out widths: none: the strict sets hold runs k1..k4, network selection used half of run k0 (IndepHeldSelPercent no longer applies).

### Claims of the text

- independent close worse than held-out: 1.167 vs 1.120: holds
- spread held-out close to independent: spread 1.143, independent 1.167, inner 1.041
- inner lower: holds; per generator sherpa: inner 1.034, spread 1.077, new 1.106, herwig: inner 1.047, spread 1.254, new 1.274
- Pythia alike: held-out 1.113, independent 1.122
- largest residuals: top ten ['herwig', 'herwig', 'herwig', 'herwig', 'pythia', 'herwig', 'herwig', 'herwig', 'herwig', 'sherpa'], Herwig with shower coupling in the top fifth of its range: 3 of 8; Spearman width vs coupling sherpa -0.202 (p 0.1676), herwig 0.384 (p 0.0065), pythia 0.216 (p 0.1384)

## Controls

- ctrl_G3X9s0_f320: ok, largest difference 3.72e-04
- ctrl_A_fac_s0: ok, largest difference 0.00e+00
- ctrl_B_fac_s1: ok, largest difference 3.18e-04
- ctrl_E_fac_s0: ok, largest difference 2.98e-04
- ctrl_P_fac_s0: ok, largest difference 9.06e-04
- ctrl_C_fac_s0_blindk0: ok, largest difference 6.10e-04
- ind_E_fac_s0_vs_fresh: ok, largest difference 1.09e-03
- ind_E_fac_s1_vs_fresh: ok, largest difference 0.00e+00
- ind_E_fac_s2_vs_fresh: ok, largest difference 0.00e+00
- ind_F_fac_s0_vs_fresh: ok, largest difference 0.00e+00
- ind_F_fac_s1_vs_fresh: ok, largest difference 0.00e+00
- ind_F_fac_s2_vs_fresh: ok, largest difference 0.00e+00
- Table 2 recomputed with this code: {'A': True, 'B': True, 'C': True, 'D': True, 'E': True, 'P': True, 'Mix': True}
