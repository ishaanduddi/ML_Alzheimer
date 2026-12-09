# Feature Analysis (binary task: CONTROL vs Cognitive Impairment)
_Generated: 2026-12-09 09:18_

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
| vq_jitter_local | vq_jitter_rap | 0.9854 |
| MFCC c0 mean | PLP c0 mean | 0.9771 |
| pros_pause_std_s | pros_pause_max_s | 0.9718 |
| vq_shimmer_local | vq_shimmer_apq3 | 0.9621 |
| PLP delta c1 std | PLP delta-delta c1 std | 0.9464 |
| MFCC delta c0 mean | PLP delta c0 mean | 0.9407 |
| PLP delta c0 std | PLP delta-delta c0 std | 0.9345 |
| MFCC delta c1 std | MFCC delta-delta c1 std | 0.9300 |
| MFCC delta c1 std | PLP delta c1 std | 0.9237 |
| pros_pause_count | pros_pause_rate_per_min | 0.9226 |
| PLP delta c2 std | PLP delta-delta c2 std | 0.9190 |
| PLP c0 std | PLP delta c0 std | 0.9124 |
| PLP c1 std | PLP delta c1 std | 0.9083 |
| MFCC delta c0 std | PLP delta c0 std | 0.9073 |
| PLP c2 std | PLP delta c2 std | 0.9048 |

## Class-wise comparison (training data)
Cohen's d = standardised mean difference (Cognitive Impairment - CONTROL). |d| around 0.2 is small, 0.5 medium and 0.8 large. This is a univariate description, not a causal or clinical finding.

| display_name | group | cohens_d |
| --- | --- | --- |
| PLP c6 mean | PLP static | -0.2859 |
| MFCC delta-delta c11 std | MFCC delta-delta | -0.2815 |
| MFCC delta-delta c7 std | MFCC delta-delta | -0.2782 |
| PLP c0 std | PLP static | 0.2487 |
| MFCC c10 mean | MFCC static | -0.2428 |
| MFCC delta-delta c9 std | MFCC delta-delta | -0.2425 |
| MFCC delta-delta c10 std | MFCC delta-delta | -0.2408 |
| MFCC delta-delta c8 std | MFCC delta-delta | -0.2395 |
| PLP c8 mean | PLP static | -0.2359 |
| PLP c12 std | PLP static | 0.2283 |
| MFCC delta-delta c6 std | MFCC delta-delta | -0.2278 |
| MFCC delta-delta c12 std | MFCC delta-delta | -0.2271 |
| MFCC delta-delta c4 std | MFCC delta-delta | -0.2262 |
| MFCC delta-delta c3 std | MFCC delta-delta | -0.2224 |
| PLP c4 mean | PLP static | -0.2154 |

Mean |d| per feature group:

| group | features | mean_abs_d | max_abs_d |
| --- | --- | --- | --- |
| MFCC delta-delta | 26 | 0.1422 | 0.2815 |
| PLP static | 26 | 0.1292 | 0.2859 |
| MFCC static | 26 | 0.1256 | 0.2428 |
| PLP delta-delta | 26 | 0.0974 | 0.1979 |
| Prosodic | 17 | 0.0935 | 0.1989 |
| PLP delta | 26 | 0.0594 | 0.1751 |
| MFCC delta | 26 | 0.0505 | 0.1343 |
| Voice quality | 5 | 0.0226 | 0.0400 |
| Demographics | 2 | 0.0221 | 0.0309 |

## PCA (Stage A, fitted on training data)
| feature_set | code | inputs | PC1 variance | PC1+PC2 variance | components_90% | components_95% |
| --- | --- | --- | --- | --- | --- | --- |
| MFCC | FS-A | 102 | 0.1920 | 0.2882 | 43 | 56 |
| PLP | FS-B | 102 | 0.2066 | 0.2917 | 44 | 56 |
| MFCC+PLP | FS-C | 180 | 0.2001 | 0.2866 | 54 | 74 |

## LDA class separability (fitted on training data, validation data projected)
With two classes LDA has exactly one discriminant component (C - 1 = 1); there is no LD2. The 2-D plots in this analysis are PCA plots.

| feature_set | code | LDA components | LDA train accuracy | LDA validation accuracy | LDA validation Macro-F1 | validation LD1 ROC-AUC | validation Fisher ratio | validation Cohen's d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | FS-A | 1 | 0.7002 | 0.6596 | 0.6499 | 0.7015 | 0.3113 | 0.8027 |
| PLP | FS-B | 1 | 0.7009 | 0.6511 | 0.6431 | 0.6803 | 0.2348 | 0.6944 |
| MFCC+PLP | FS-C | 1 | 0.7427 | 0.6511 | 0.6390 | 0.7035 | 0.3225 | 0.8135 |

## Observations
- The first two principal components explain between 28.7% and 29.2% of the variance, so a 2-D PCA plot shows only part of the information; overlapping classes in the PCA plot do not mean the classes are inseparable.
- PCA is unsupervised (it ignores the labels); LDA uses the labels to find the single direction that best separates CONTROL from Cognitive Impairment.
- The best linear separability on validation data was obtained with **MFCC** (LDA validation Macro-F1 = 0.650, LD1 ROC-AUC = 0.701). A large gap between LDA training and validation accuracy indicates over-fitting of the linear projection.
