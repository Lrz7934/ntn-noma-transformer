# Overnight-C2 variant C1p

alpha range: [0.05, 0.45]
Loss config: JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5, lambda_col=10.0, lambda_row=5.0, lambda_sic=0.0, min_gain_gap=1.5, Pt=1.0)

Final alpha stats: mean=0.4500, std=0.0000

| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Random (α=0.25) | 3.785 ± 1.936 |  78.6% | 100.0% | 0.134 | 0.000 | 0.064 |
| Channel-Gap (α=0.25) | 3.372 ± 1.420 |  70.1% | 100.0% | 0.048 | 0.000 | 0.165 |
| Local-Search (α=0.25) | 4.813 ± 2.321 | 100.0% | 100.0% | 0.003 | 0.000 | 10.378 |
| Transformer+α (model, C1p) | 4.892 ± 2.334 | 101.6% | 100.0% | 0.115 | 0.000 | 0.056 |
| Transformer+α+LS(1) (C1p) | 5.156 ± 2.426 | 107.1% | 100.0% | 0.006 | 0.000 | 3.249 |
| Transformer+α+LS(2) (C1p) | 5.201 ± 2.454 | 108.0% | 100.0% | 0.003 | 0.000 | 6.401 |
| LS pairs + learned α (C1p) | 5.203 ± 2.457 | 108.1% | 100.0% | 0.003 | 0.000 | 10.412 |
