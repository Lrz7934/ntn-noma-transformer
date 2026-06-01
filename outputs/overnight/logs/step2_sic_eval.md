# Step 2: Transformer + SIC-aware soft loss

| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Random | 3.785 ± 1.936 |  78.6% | 100.0% | 0.134 | 0.000 | 0.044 |
| Channel-Gap | 3.372 ± 1.420 |  70.1% | 100.0% | 0.048 | 0.000 | 0.128 |
| Local-Search | 4.813 ± 2.321 | 100.0% | 100.0% | 0.003 | 0.000 | 8.003 |
| Transformer + SIC loss (ours) | 4.364 ± 2.084 |  90.7% | 100.0% | 0.133 | 0.000 | 4.350 |
