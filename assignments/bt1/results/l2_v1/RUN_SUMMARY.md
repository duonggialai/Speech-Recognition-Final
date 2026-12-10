# BT1 baseline run

- Status: PASS
- Dataset: train={'files': 140, 'speakers': 28, 'labels': {'a': 28, 'e': 28, 'i': 28, 'o': 28, 'u': 28}, 'failed': 0}, test={'files': 70, 'speakers': 14, 'labels': {'a': 14, 'e': 14, 'i': 14, 'o': 14, 'u': 14}, 'failed': 0}
- Vector normalization: l2
- Failed-file policy: failed test files count as incorrect
- Model selection note: best N_FFT is reported only because the exam explicitly requires comparison of all three required FFT sizes.

## Accuracy

| N_FFT | Correct | Success | Failed | Expected | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 512 | 61 | 70 | 0 | 70 | 0.871429 |
| 1024 | 61 | 70 | 0 | 70 | 0.871429 |
| 2048 | 61 | 70 | 0 | 70 | 0.871429 |

## Best required configuration: N_FFT=512

| Label | Correct | Expected | Failed | Accuracy | Most confused with | Count |
|---|---:|---:|---:|---:|---|---:|
| /a/ | 13 | 14 | 0 | 0.928571 | o | 1 |
| /e/ | 13 | 14 | 0 | 0.928571 | o | 1 |
| /i/ | 11 | 14 | 0 | 0.785714 | u | 3 |
| /o/ | 12 | 14 | 0 | 0.857143 | a | 1 |
| /u/ | 12 | 14 | 0 | 0.857143 | i | 2 |

The confusion matrix counts successful predictions only; failed files remain in the accuracy denominator and are listed in predictions.csv.
