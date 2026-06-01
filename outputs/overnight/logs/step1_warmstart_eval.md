# Step 1: Transformer -> LS warm-start evaluation

Test set: 2000 samples (same as README §7.2)

| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Random | 3.785 ± 1.936 |  78.6% | 100.0% | 0.134 | 0.000 | 0.042 |
| Channel-Gap | 3.372 ± 1.420 |  70.1% | 100.0% | 0.048 | 0.000 | 0.122 |
| Local-Search | 4.813 ± 2.321 | 100.0% | 100.0% | 0.003 | 0.000 | 7.703 |
| Transformer (NTN) | 4.357 ± 2.081 |  90.5% | 100.0% | 0.135 | 0.000 | 4.297 |
| Transformer + LS (1 sweep) | 4.777 ± 2.288 |  99.2% | 100.0% | 0.006 | 0.000 | 7.132 |
| Transformer + LS (2 sweeps) | 4.816 ± 2.319 | 100.0% | 100.0% | 0.003 | 0.000 | 9.773 |
