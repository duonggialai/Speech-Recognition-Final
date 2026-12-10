# BT1 feature validation

Selection uses only the 28 official train speakers with GroupKFold.

| Pre-emphasis | Magnitude transform | Smooth bins | Normalization | N_FFT | Mean accuracy | Std | Min | Max |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 0.00 | log1p | 5 | l2 | 512 | 0.920000 | 0.032998 | 0.880000 | 0.966667 |

Selected by validation: `l2`.
