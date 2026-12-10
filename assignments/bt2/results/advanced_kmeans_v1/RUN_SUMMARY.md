# BT2 run summary

- Mode: advanced
- Status: PASS
- Dataset: train={'files': 140, 'speakers': 28, 'labels': {'a': 28, 'e': 28, 'i': 28, 'o': 28, 'u': 28}, 'failed': 0}, test={'files': 70, 'speakers': 14, 'labels': {'a': 14, 'e': 14, 'i': 14, 'o': 14, 'u': 14}, 'failed': 0}
- Feature: 13 MFCC coefficients including C0
- Failed-file policy: failed test files count as incorrect
- Baseline: 56/70 = 0.800000

## Advanced K-means

- K=2: 65/70 = 0.928571, failed=0
- K=3: 61/70 = 0.871429, failed=0
- K=4: 63/70 = 0.900000, failed=0
- K=5: 61/70 = 0.871429, failed=0
- Best observed K for required reporting: K=2
