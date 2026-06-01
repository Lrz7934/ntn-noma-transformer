# Overnight-C2 variant C2p

alpha range: [0.05, 0.3]
Loss config: JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5, lambda_col=10.0, lambda_row=5.0, lambda_sic=0.0, min_gain_gap=1.5, Pt=1.0)

Final alpha stats: mean=0.3000, std=0.0000

| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Random (α=0.25) | 3.785 ± 1.936 |  78.6% | 100.0% | 0.134 | 0.000 | 0.057 |
| Channel-Gap (α=0.25) | 3.372 ± 1.420 |  70.1% | 100.0% | 0.048 | 0.000 | 0.165 |
| Local-Search (α=0.25) | 4.813 ± 2.321 | 100.0% | 100.0% | 0.003 | 0.000 | 10.391 |
| Transformer+α (model, C2p) | 4.549 ± 2.180 |  94.5% | 100.0% | 0.124 | 0.000 | 0.053 |
| Transformer+α+LS(1) (C2p) | 4.886 ± 2.335 | 101.5% | 100.0% | 0.006 | 0.000 | 3.262 |
| Transformer+α+LS(2) (C2p) | 4.933 ± 2.362 | 102.5% | 100.0% | 0.003 | 0.000 | 6.426 |
| LS pairs + learned α (C2p) | 4.936 ± 2.364 | 102.5% | 100.0% | 0.003 | 0.000 | 10.510 |
