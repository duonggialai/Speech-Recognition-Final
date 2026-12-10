# BT1 baseline run

- Status: PASS
- Dataset: train={'files': 140, 'speakers': 28, 'labels': {'a': 28, 'e': 28, 'i': 28, 'o': 28, 'u': 28}, 'failed': 0}, test={'files': 70, 'speakers': 14, 'labels': {'a': 14, 'e': 14, 'i': 14, 'o': 14, 'u': 14}, 'failed': 0}
- Pre-emphasis: 0.0
- Magnitude transform: log1p
- Frequency smoothing bins: 5
- Vector normalization: l2
- Failed-file policy: failed test files count as incorrect
- Model selection note: best N_FFT is reported only because the exam explicitly requires comparison of all three required FFT sizes.

## Accuracy

| N_FFT | Correct | Success | Failed | Expected | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 512 | 62 | 70 | 0 | 70 | 0.885714 |
| 1024 | 63 | 70 | 0 | 70 | 0.900000 |
| 2048 | 63 | 70 | 0 | 70 | 0.900000 |

## Best required configuration: N_FFT=1024

| Label | Correct | Expected | Failed | Accuracy | Most confused with | Count |
|---|---:|---:|---:|---:|---|---:|
| /a/ | 13 | 14 | 0 | 0.928571 | o | 1 |
| /e/ | 12 | 14 | 0 | 0.857143 | o | 2 |
| /i/ | 11 | 14 | 0 | 0.785714 | u | 3 |
| /o/ | 13 | 14 | 0 | 0.928571 | a | 1 |
| /u/ | 14 | 14 | 0 | 1.000000 |  | 0 |

The confusion matrix counts successful predictions only; failed files remain in the accuracy denominator and are listed in predictions.csv.
