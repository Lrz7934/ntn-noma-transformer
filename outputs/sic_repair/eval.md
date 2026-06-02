# SIC-aware repair evaluation

Test set: 2000 samples, K=12, N=6, channel=ntn_mix.
Targets (from project rules): sum-rate (4.65, 4.8), SIC fail ≤ 0.01, latency (4.8, 5.5) ms/sample.

| method | sum-rate | SIC fail | ms/sample | meets sum-rate | meets SIC | meets latency |
|---|---:|---:|---:|:---:|:---:|:---:|
| Local-Search | 4.813 | 0.003 | 10.39 | ✗ | ✓ | ✗ |
| Transformer (NTN) | 4.357 | 0.135 | 3.26 | ✗ | ✗ | ✗ |
| Transformer + SIC repair (drop ok) | 4.642 | 0.000 | 3.82 | ✗ | ✓ | ✗ |
| Transformer + SIC repair (no drop) | 4.642 | 0.001 | 3.81 | ✗ | ✓ | ✗ |
| Transformer + LS (1 sweep) | 4.777 | 0.006 | 6.34 | ✓ | ✓ | ✗ |
