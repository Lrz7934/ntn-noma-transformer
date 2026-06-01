# Overnight-C variant C1

Loss config: JointPowerLossConfig(lambda_sr=0.2, lambda_bce=1.0, lambda_col=10.0, lambda_row=5.0, lambda_sic=0.0, min_gain_gap=1.5, Pt=1.0)

| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Random (fixed α) | 3.785 ± 1.936 |  78.6% | 100.0% | 0.134 | 0.000 | 0.058 |
| Channel-Gap (fixed α) | 3.372 ± 1.420 |  70.1% | 100.0% | 0.048 | 0.000 | 0.168 |
| Local-Search (fixed α) | 4.813 ± 2.321 | 100.0% | 100.0% | 0.003 | 0.000 | 10.532 |
| Transformer+α (C1) | 4.957 ± 2.298 | 103.0% | 100.0% | 0.125 | 0.000 | 0.060 |
| Transformer+α+LS(1) (C1) | 5.250 ± 2.457 | 109.1% | 100.0% | 0.005 | 0.000 | 3.274 |
| Transformer+α+LS(2) (C1) | 5.277 ± 2.477 | 109.6% | 100.0% | 0.003 | 0.000 | 6.356 |
