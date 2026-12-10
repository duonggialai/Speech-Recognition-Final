# BT1 feature validation

Selection uses only the 28 official train speakers with GroupKFold.

| Pre-emphasis | Magnitude transform | Normalization | N_FFT | Mean accuracy | Std | Min | Max |
|---:|---|---|---:|---:|---:|---:|---:|
| 0.95 | log1p | l2 | 512 | 0.877333 | 0.041793 | 0.833333 | 0.933333 |

Selected by validation: `l2`.
