# BT2 basic baseline: MFCC mean prototypes

- Status: PASS
- Advanced K-means K=2,3,4,5: not started
- Dataset: train={'files': 140, 'speakers': 28, 'labels': {'a': 28, 'e': 28, 'i': 28, 'o': 28, 'u': 28}, 'failed': 0}, test={'files': 70, 'speakers': 14, 'labels': {'a': 14, 'e': 14, 'i': 14, 'o': 14, 'u': 14}, 'failed': 0}
- Feature: 13 MFCC coefficients including C0
- Training: equal-weight mean over frames, then equal-weight mean over 28 files per vowel
- Test decision: minimum Euclidean distance to five mean prototypes
- Failed-file policy: failed test files count as incorrect
- Result: 56/70 = 0.800000
