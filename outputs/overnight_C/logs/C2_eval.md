# Overnight-C variant C2

Loss config: JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5, lambda_col=10.0, lambda_row=5.0, lambda_sic=0.0, min_gain_gap=1.5, Pt=1.0)

| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Random (fixed α) | 3.785 ± 1.936 |  78.6% | 100.0% | 0.134 | 0.000 | 0.059 |
| Channel-Gap (fixed α) | 3.372 ± 1.420 |  70.1% | 100.0% | 0.048 | 0.000 | 0.170 |
| Local-Search (fixed α) | 4.813 ± 2.321 | 100.0% | 100.0% | 0.003 | 0.000 | 10.650 |
| Transformer+α (C2) | 4.968 ± 2.353 | 103.2% | 100.0% | 0.114 | 0.000 | 0.092 |
| Transformer+α+LS(1) (C2) | 5.222 ± 2.445 | 108.5% | 100.0% | 0.006 | 0.000 | 3.346 |
| Transformer+α+LS(2) (C2) | 5.269 ± 2.477 | 109.5% | 100.0% | 0.003 | 0.000 | 6.579 |
