# Feature Analysis (three-class task: CONTROL / MCI / ADRD)
_Generated: 2026-12-09 10:11_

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
Cohen's d = standardised mean difference of MCI and of ADRD relative to CONTROL. |d| around 0.2 is small, 0.5 medium and 0.8 large. This is a univariate description, not a causal or clinical finding.

| display_name | group | d_MCI_vs_CONTROL | d_ADRD_vs_CONTROL |
| --- | --- | --- | --- |
| pros_energy_mean_db | Prosodic | 0.6814 | -0.1069 |
| MFCC c0 mean | MFCC static | 0.6258 | -0.1158 |
| PLP c0 mean | PLP static | 0.5982 | -0.1497 |
| MFCC c4 mean | MFCC static | -0.5821 | -0.0690 |
| PLP c0 std | PLP static | 0.5533 | 0.1291 |
| MFCC c0 std | MFCC static | 0.5470 | -0.0059 |
| PLP c6 mean | PLP static | -0.5262 | -0.1963 |
| MFCC c2 std | MFCC static | 0.4997 | 0.0394 |
| PLP delta-delta c4 mean | PLP delta-delta | 0.4953 | 0.0054 |
| MFCC delta-delta c4 mean | MFCC delta-delta | 0.4797 | -0.0460 |
| PLP delta c0 std | PLP delta | 0.4793 | 0.0128 |
| PLP delta-delta c8 std | PLP delta-delta | -0.4752 | -0.0921 |
| PLP delta-delta c11 std | PLP delta-delta | -0.4712 | -0.0057 |
| pros_pause_count | Prosodic | 0.4641 | -0.1269 |
| PLP c4 mean | PLP static | -0.4637 | -0.1214 |

Mean |d| per feature group:

| group | features | mean_abs_d_MCI_vs_CONTROL | mean_abs_d_ADRD_vs_CONTROL |
| --- | --- | --- | --- |
| MFCC delta-delta | 26 | 0.1794 | 0.1586 |
| Prosodic | 17 | 0.2526 | 0.1435 |
| PLP static | 26 | 0.2592 | 0.1045 |
| Demographics | 2 | 0.1217 | 0.0831 |
| MFCC delta | 26 | 0.1413 | 0.0779 |
| PLP delta-delta | 26 | 0.2420 | 0.0773 |
| MFCC static | 26 | 0.3165 | 0.0753 |
| PLP delta | 26 | 0.1604 | 0.0518 |
| Voice quality | 5 | 0.0530 | 0.0377 |

## PCA (Stage A, fitted on training data)
| feature_set | code | inputs | PC1 variance | PC1+PC2 variance | components_90% | components_95% |
| --- | --- | --- | --- | --- | --- | --- |
| MFCC | FS-A | 102 | 0.1920 | 0.2882 | 43 | 56 |
| PLP | FS-B | 102 | 0.2066 | 0.2917 | 44 | 56 |
| MFCC+PLP | FS-C | 180 | 0.2001 | 0.2866 | 54 | 74 |

## LDA class separability (fitted on training data, validation data projected)
With three classes LDA has at most two discriminant components (C - 1 = 2), shown as LD1 vs LD2 plots. The Fisher criterion trace(S_w^-1 S_b) is computed on the projected validation data.

| feature_set | code | LDA components | LD1 / LD2 between-class variance | LDA train accuracy | LDA validation accuracy | LDA validation Macro-F1 | validation Fisher criterion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | FS-A | 2 | 0.615 / 0.385 | 0.6591 | 0.6170 | 0.5455 | 0.2403 |
| PLP | FS-B | 2 | 0.657 / 0.343 | 0.6676 | 0.5915 | 0.5231 | 0.1948 |
| MFCC+PLP | FS-C | 2 | 0.634 / 0.366 | 0.7038 | 0.6085 | 0.5104 | 0.2473 |

## Observations
- The first two principal components explain between 28.7% and 29.2% of the variance, so a 2-D PCA plot shows only part of the information; overlapping classes in the PCA plot do not mean the classes are inseparable.
- PCA is unsupervised (it ignores the labels); LDA uses the labels to find the (at most two) directions that best separate CONTROL, MCI and ADRD.
- The best linear separability on validation data was obtained with **MFCC** (LDA validation Macro-F1 = 0.545, Fisher criterion = 0.240). A large gap between LDA training and validation accuracy indicates over-fitting of the linear projection.
