# Overnight-C variant C3

Loss config: JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5, lambda_col=10.0, lambda_row=5.0, lambda_sic=50.0, min_gain_gap=1.5, Pt=1.0)

| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Random (fixed α) | 3.785 ± 1.936 |  78.6% | 100.0% | 0.134 | 0.000 | 0.058 |
| Channel-Gap (fixed α) | 3.372 ± 1.420 |  70.1% | 100.0% | 0.048 | 0.000 | 0.167 |
| Local-Search (fixed α) | 4.813 ± 2.321 | 100.0% | 100.0% | 0.003 | 0.000 | 10.345 |
| Transformer+α (C3) | 4.967 ± 2.352 | 103.2% | 100.0% | 0.115 | 0.000 | 0.060 |
| Transformer+α+LS(1) (C3) | 5.220 ± 2.446 | 108.5% | 100.0% | 0.007 | 0.000 | 3.289 |
| Transformer+α+LS(2) (C3) | 5.269 ± 2.477 | 109.5% | 100.0% | 0.004 | 0.000 | 6.480 |
