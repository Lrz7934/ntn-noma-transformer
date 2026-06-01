# Overnight-C2 variant C3p

alpha range: [0.05, 0.45]
Loss config: JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5, lambda_col=10.0, lambda_row=5.0, lambda_sic=50.0, min_gain_gap=1.5, Pt=1.0)

Final alpha stats: mean=0.4500, std=0.0000

| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Random (α=0.25) | 3.785 ± 1.936 |  78.6% | 100.0% | 0.134 | 0.000 | 0.058 |
| Channel-Gap (α=0.25) | 3.372 ± 1.420 |  70.1% | 100.0% | 0.048 | 0.000 | 0.166 |
| Local-Search (α=0.25) | 4.813 ± 2.321 | 100.0% | 100.0% | 0.003 | 0.000 | 10.329 |
| Transformer+α (model, C3p) | 4.899 ± 2.336 | 101.8% | 100.0% | 0.117 | 0.000 | 0.052 |
| Transformer+α+LS(1) (C3p) | 5.153 ± 2.424 | 107.1% | 100.0% | 0.007 | 0.000 | 3.276 |
| Transformer+α+LS(2) (C3p) | 5.201 ± 2.455 | 108.1% | 100.0% | 0.004 | 0.000 | 6.454 |
| LS pairs + learned α (C3p) | 5.203 ± 2.457 | 108.1% | 100.0% | 0.003 | 0.000 | 10.555 |
