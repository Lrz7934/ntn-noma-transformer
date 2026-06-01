# Step 3: K-scaling experiment

## K=8, N=4
| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Random | 3.885 ± 2.378 |  80.9% | 100.0% | 0.135 | 0.000 | 0.032 |
| Channel-Gap | 3.643 ± 1.814 |  75.9% | 100.0% | 0.069 | 0.000 | 0.090 |
| Local-Search | 4.803 ± 2.748 | 100.0% | 100.0% | 0.007 | 0.000 | 2.072 |
| Transformer | 4.481 ± 2.544 |  93.3% | 100.0% | 0.126 | 0.000 | 5.465 |

## K=12, N=6
| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Random | 3.785 ± 1.936 |  78.6% | 100.0% | 0.134 | 0.000 | 0.043 |
| Channel-Gap | 3.372 ± 1.420 |  70.1% | 100.0% | 0.048 | 0.000 | 0.124 |
| Local-Search | 4.813 ± 2.321 | 100.0% | 100.0% | 0.003 | 0.000 | 7.826 |
| Transformer | 4.349 ± 2.054 |  90.4% | 100.0% | 0.135 | 0.000 | 5.076 |

## K=16, N=8
| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Random | 3.929 ± 1.723 |  77.0% | 100.0% | 0.125 | 0.000 | 0.055 |
| Channel-Gap | 3.405 ± 1.262 |  66.8% | 100.0% | 0.037 | 0.000 | 0.163 |
| Local-Search | 5.101 ± 2.114 | 100.0% | 100.0% | 0.002 | 0.000 | 20.558 |
| Transformer | 4.532 ± 1.848 |  88.8% | 100.0% | 0.141 | 0.000 | 5.558 |

