# Alpha sweep summary

Samples: 2000; K=12, N=6; channel=ntn_mix; Rmin diagnostic=0.5

## Key rows

| method | alpha_s | sum-rate | weak mean | weak p5 | Jain | SIC fail | ms/sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| LS fixed pairs | 0.25 | 4.813 | 0.334 | 0.089 | 0.298 | 0.003 | 10.509 |
| LS fixed pairs | 0.45 | 5.203 | 0.230 | 0.064 | 0.292 | 0.003 | 10.509 |
| LS reopt pairs | 0.45 | 5.233 | 0.185 | 0.067 | 0.296 | 0.000 | 10.652 |
| Transformer+LS1 fixed pairs | 0.45 | 5.169 | 0.224 | 0.063 | 0.291 | 0.006 | 7.705 |

## Files

- CSV: `outputs/alpha_sweep/alpha_sweep.csv`
- Figure: `outputs/alpha_sweep/fig_alpha_sweep.png`
