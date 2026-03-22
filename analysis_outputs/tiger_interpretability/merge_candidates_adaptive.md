# Merge candidates for Adaptive

Total model parameters: 821932

## Top pairwise merge candidates

| Pair | Width | Save % | BN delta | Mask delta | BN ratio | Mask ratio | Risk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 62-63 | 20 | 1.91% | 1.333 | 0.839 | 0.946 | 0.644 | low |
| 61-62 | 20 | 1.91% | 1.397 | 0.780 | 0.979 | 0.726 | medium |
| 60-61 | 20 | 1.91% | 1.402 | 0.793 | 0.933 | 0.800 | medium |
| 64-65 | 20 | 1.91% | 1.406 | 0.801 | 1.005 | 0.717 | medium |
| 63-64 | 20 | 1.91% | 1.355 | 0.890 | 0.919 | 0.880 | low |

## Group sharing options

| Width | Heads | Save % | Mean BN ratio | Mean Mask ratio | Risk |
| --- | --- | --- | --- | --- | --- |
| 20 | 8 | 13.40% | 0.974 | 0.826 | low |
| 10 | 8 | 6.75% | 0.977 | 0.945 | low |
| 1 | 40 | 4.31% | 0.997 | 1.166 | high |
| 4 | 10 | 3.56% | 0.931 | 1.004 | medium |

Risk heuristic:
- `low`: better than baseline on both heads and below the median delta.
- `medium`: close to baseline on both heads.
- `high`: at least one head looks clearly more sensitive than baseline.
