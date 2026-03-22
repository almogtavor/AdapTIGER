# Merge candidates for BandMix

Total model parameters: 821932

## Top pairwise merge candidates

| Pair | Width | Save % | BN delta | Mask delta | BN ratio | Mask ratio | Risk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 59-60 | 20 | 1.91% | 1.437 | 0.859 | 1.005 | 0.823 | medium |
| 62-63 | 20 | 1.91% | 1.378 | 1.051 | 0.978 | 0.806 | low |
| 63-64 | 20 | 1.91% | 1.413 | 1.024 | 0.958 | 1.013 | medium |
| 64-65 | 20 | 1.91% | 1.382 | 1.061 | 0.989 | 0.950 | low |
| 60-61 | 20 | 1.91% | 1.434 | 1.039 | 0.954 | 1.049 | medium |

## Group sharing options

| Width | Heads | Save % | Mean BN ratio | Mean Mask ratio | Risk |
| --- | --- | --- | --- | --- | --- |
| 20 | 8 | 13.40% | 0.984 | 0.967 | low |
| 10 | 8 | 6.75% | 0.976 | 0.952 | low |
| 1 | 40 | 4.31% | 0.998 | 1.251 | high |
| 4 | 10 | 3.56% | 1.013 | 1.111 | high |

Risk heuristic:
- `low`: better than baseline on both heads and below the median delta.
- `medium`: close to baseline on both heads.
- `high`: at least one head looks clearly more sensitive than baseline.
