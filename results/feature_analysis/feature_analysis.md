# Feature Analysis (three-class task: CONTROL / MCI / ADRD)
_Generated: 2026-12-09 15:32_

## Feature counts
- Feature groups: {'mfcc': 26, 'mfcc_delta': 26, 'mfcc_delta2': 26, 'plp': 26, 'plp_delta': 26, 'plp_delta2': 26, 'prosodic': 17, 'voice_quality': 5}
- Cached features per set (acoustic + prosodic + voice quality): {'MFCC': 100, 'PLP': 100, 'MFCC+PLP': 178}; age and gender are added for the models (24 auxiliary features in total).
- Missing values per set (before median imputation): {'MFCC': 0, 'PLP': 0, 'MFCC+PLP': 0}
- Failed audio extractions: 0

## Correlation analysis (Pearson, training data, FS-C)
- Pairs with |r| >= 0.9: MFCC block = 2, PLP block = 6, all features = 17.
- Highly correlated pairs carry largely the same information (redundancy). MFCC and PLP both describe the spectral envelope, so cross-correlation between the two groups is expected; delta and delta-delta statistics are usually much less correlated with the static statistics.

Top correlated pairs (all features):

| feature_1 | feature_2 | correlation |
| --- | --- | --- |
| vq_jitter_local | vq_jitter_rap | 0.9856 |
| MFCC c0 mean | PLP c0 mean | 0.9781 |
| pros_pause_std_s | pros_pause_max_s | 0.9696 |
| vq_shimmer_local | vq_shimmer_apq3 | 0.9641 |
| PLP delta c1 std | PLP delta-delta c1 std | 0.9474 |
| MFCC delta c0 mean | PLP delta c0 mean | 0.9383 |
| PLP delta c0 std | PLP delta-delta c0 std | 0.9339 |
| MFCC delta c1 std | MFCC delta-delta c1 std | 0.9295 |
| MFCC delta c1 std | PLP delta c1 std | 0.9258 |
| pros_pause_count | pros_pause_rate_per_min | 0.9237 |
| PLP delta c2 std | PLP delta-delta c2 std | 0.9163 |
| PLP c1 std | PLP delta c1 std | 0.9161 |
| MFCC delta c0 std | PLP delta c0 std | 0.9114 |
| PLP c0 std | PLP delta c0 std | 0.9111 |
| MFCC delta c1 mean | PLP delta c1 mean | 0.9061 |

## PCA (Stage A, fitted on training data)
| feature_set | code | inputs | PC1 variance | PC1+PC2 variance | components_90% | components_95% |
| --- | --- | --- | --- | --- | --- | --- |
| MFCC | FS-A | 102 | 0.1914 | 0.2870 | 43 | 56 |
| PLP | FS-B | 102 | 0.2081 | 0.2930 | 44 | 56 |
| MFCC+PLP | FS-C | 180 | 0.2012 | 0.2856 | 54 | 74 |

## LDA class separability (fitted on training data, validation data projected)
With three classes LDA has at most two discriminant components (C - 1 = 2), shown as LD1 vs LD2 plots. The Fisher criterion trace(S_w^-1 S_b) is computed on the projected validation data.

| feature_set | code | LDA components | LD1 / LD2 between-class variance | LDA train accuracy | LDA validation accuracy | LDA validation Macro-F1 | validation Fisher criterion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | FS-A | 2 | 0.605 / 0.395 | 0.6726 | 0.5660 | 0.4417 | 0.2023 |
| PLP | FS-B | 2 | 0.626 / 0.374 | 0.6605 | 0.5915 | 0.5003 | 0.2408 |
| MFCC+PLP | FS-C | 2 | 0.611 / 0.389 | 0.6995 | 0.5660 | 0.4659 | 0.2101 |

## Observations
- The first two principal components explain between 28.6% and 29.3% of the variance, so a 2-D PCA plot shows only part of the information; overlapping classes in the PCA plot do not mean the classes are inseparable.
- PCA is unsupervised (it ignores the labels); LDA uses the labels to find the (at most two) directions that best separate CONTROL, MCI and ADRD.
- The best linear separability on validation data was obtained with **PLP** (LDA validation Macro-F1 = 0.500, Fisher criterion = 0.241). A large gap between LDA training and validation accuracy indicates over-fitting of the linear projection.
