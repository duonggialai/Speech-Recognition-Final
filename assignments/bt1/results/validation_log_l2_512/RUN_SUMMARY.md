# BT1 feature validation

Selection uses only the 28 official train speakers with GroupKFold.

| Magnitude transform | Normalization | N_FFT | Mean accuracy | Std | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| log1p | l2 | 512 | 0.920000 | 0.046904 | 0.866667 | 0.966667 |

Selected by validation: `l2`.
