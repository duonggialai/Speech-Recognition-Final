# BT1 normalization validation

Selection uses only the 28 official train speakers with GroupKFold.

| Normalization | N_FFT | Mean accuracy | Std | Min | Max |
|---|---:|---:|---:|---:|---:|
| none | 512 | 0.690667 | 0.058233 | 0.633333 | 0.766667 |
| l2 | 512 | 0.865333 | 0.067065 | 0.766667 | 0.933333 |

Selected by validation: `l2`.
