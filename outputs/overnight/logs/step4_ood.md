# Step 4: OOD evaluation across link-mix distributions

## ID (0.4/0.3/0.3)
| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Channel-Gap | 3.410 ± 1.469 |  70.3% | 100.0% | 0.048 | 0.000 | 0.127 |
| Local-Search | 4.848 ± 2.360 | 100.0% | 100.0% | 0.004 | 0.000 | 7.878 |
| Transformer | 4.444 ± 2.131 |  91.7% | 100.0% | 0.135 | 0.000 | 3.913 |

## OOD SatHeavy (0.7/0.2/0.1)
| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Channel-Gap | 1.538 ± 1.062 |  83.1% | 100.0% | 0.049 | 0.000 | 0.121 |
| Local-Search | 1.852 ± 1.494 | 100.0% | 100.0% | 0.003 | 0.000 | 7.089 |
| Transformer | 1.728 ± 1.448 |  93.3% | 100.0% | 0.189 | 0.000 | 3.375 |

## OOD UAVHeavy (0.1/0.1/0.8)
| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |
|---|---|---|---|---|---|---|
| Channel-Gap | 7.902 ± 1.665 |  71.5% | 100.0% | 0.035 | 0.000 | 0.124 |
| Local-Search | 11.058 ± 1.858 | 100.0% | 100.0% | 0.000 | 0.000 | 8.187 |
| Transformer | 9.580 ± 1.981 |  86.6% | 100.0% | 0.060 | 0.000 | 3.213 |

