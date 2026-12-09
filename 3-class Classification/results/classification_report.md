# Classification Report - Three-class Speech Classification (CONTROL / MCI / ADRD)
_Generated automatically on 2026-12-09 21:05 from the notebook results._

> Academic research prototype - not a clinical diagnostic tool.

## 1. Dataset and three-class task
### Original diagnosis labels (recordings used)
| original_diagnosis | recordings | final_class |
| --- | --- | --- |
| Control | 1140 | CONTROL |
| ProbableAD | 441 | ADRD |
| MCI | 268 | MCI |
| AD | 170 | ADRD |
| PPA | 39 | ADRD |

### Class definition
- Class 0: **CONTROL**; class 1: **MCI**; class 2: **ADRD** = ProbableAD + AD + PPA.

| class_id | class | recordings | percent |
| --- | --- | --- | --- |
| 0 | CONTROL | 1140 | 55.4 |
| 1 | MCI | 268 | 13.0 |
| 2 | ADRD | 650 | 31.6 |

### Train / validation / test split
The official test set is kept as the held-out test set; a validation subset (about 15 %) is taken from the official training set, stratified by class (CONTROL / MCI / ADRD) and grouped by UID (random_state = 42). The partitions are the same as in the binary version. Each UID appears in exactly one partition.

| partition | recordings | CONTROL | MCI | ADRD |
| --- | --- | --- | --- | --- |
| train | 1411 | 781 (55.4%) | 186 (13.2%) | 444 (31.5%) |
| val | 235 | 130 (55.3%) | 31 (13.2%) | 74 (31.5%) |
| test | 412 | 229 (55.6%) | 51 (12.4%) | 132 (32.0%) |
| total | 2058 | 1140 (55.4%) | 268 (13.0%) | 650 (31.6%) |

## 2. Feature extraction
- **MFCC**: 13 coefficients (16 kHz, FFT 512, 25 ms Hann window, 10 ms hop, 40 Mel bands); mean and std of the static (26), delta (26) and delta-delta (26) coefficients = 78 features.
- **PLP**: 13 cepstral coefficients (Bark filterbank, equal-loudness pre-emphasis, cube-root compression, LPC order 12); static (26), delta (26) and delta-delta (26) statistics = 78 features.
- Delta / delta-delta: librosa.feature.delta over the frame-level coefficients (9-frame window), computed inside speech runs; only speech frames enter the mean / std.
- **Auxiliary features (24)**: prosodic 17 (pitch, energy, pauses, durations, speaking / articulation rate), voice quality 5 (jitter, shimmer, HNR) and 2 demographics (age, gender).

| Code | Feature set | Acoustic (static + delta + delta-delta) | Auxiliary | Classical-model inputs | Sequence channels per frame (deep models + 24 auxiliary) |
| --- | --- | --- | --- | --- | --- |
| FS-A | MFCC | 78 | 24 | 102 | 39 |
| FS-B | PLP | 78 | 24 | 102 | 39 |
| FS-C | MFCC+PLP | 156 | 24 | 180 | 78 |

- Failed audio extractions: 0.

## 3. Class weighting
| Model | Existing imbalance mechanism (weights from the training labels only) |
| --- | --- |
| XGBoost | balanced `sample_weight` (compute_sample_weight) |
| SVM (RBF), Logistic Regression, Decision Tree | `class_weight="balanced"` |
| Random Forest | `class_weight="balanced_subsample"` |
| Stacking | base models / meta-classifier keep their own class_weight (the XGBoost base model is unweighted) |
| CNN-LSTM, CNN-BiLSTM-Attention | class-weighted cross-entropy (compute_class_weight) |
| TempoBoostNet | BiLSTM stage: the same class-weighted loss; XGBoost stage: balanced `sample_weight` |

No oversampling or synthetic data is used, and the validation and test sets keep their natural distribution.

## 4. TempoBoostNet
- **From the reference paper** (Kuppusamy & Rajesh, Egyptian Informatics Journal 34 (2026) 100978, Sections 3.3.5, 3.4, Table 3): standardised frame-level features (25 ms / 10 ms) -> 2-layer BiLSTM (128 units per direction) -> hidden states **summed over time** (256-d) -> XGBoost (500 trees, depth 6, subsample 0.8, learning rate 0.05); dropout 0.6, L2 kernel regularisation 0.02, Dense(32, swish), Adam (0.001), gradient clipping 1.0, batch 32, 100 epochs.
- **Project adaptations**: input = 39 / 39 / 78 MFCC / PLP channels (no chroma, spectral contrast, log-Mel or Wav2Vec 2.0); the 24 auxiliary features pass through a small dense branch (16 swish units) and are fused with the temporal representation; the BiLSTM is first trained with a temporary head (Dense(32, swish) + auxiliary branch -> three logits, class-weighted loss); the output layer is then removed and XGBoost is fitted on the TRAINING representations (256-d sum + 16-d auxiliary), three-class XGBoost (multi:softprob); recurrent dropout 0.3 is applied as inter-layer dropout because cuDNN LSTMs do not support recurrent dropout (not equivalent); best epoch by validation Macro-F1 with early stopping. This is an adaptation, not an exact reproduction of the paper.

## 5. All 27 configurations (validation Macro-F1 for selection, test metrics reported)
Precision and recall are macro averages over the three classes; ROC-AUC is the macro one-vs-rest AUC (each class's probability column against the other two classes). `n_features` = classical-model inputs, or frame channels for the sequence models (which also receive `n_auxiliary` = 24 auxiliary features). Classical models had a small hyperparameter search on the validation set and the networks used validation-based epoch selection, so validation scores are slightly optimistic; the untouched test set gives the unbiased estimate.

| feature_set | model | n_features | n_auxiliary | val_macro_f1 | test_accuracy | test_precision_macro | test_recall_macro | test_macro_f1 | test_f1_weighted | test_roc_auc | test_balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | XGBoost | 102 | 24 | 0.5255 | 0.5728 | 0.5138 | 0.5331 | 0.5212 | 0.5778 | 0.7232 | 0.5331 |
| MFCC | SVM | 102 | 24 | 0.5055 | 0.5971 | 0.5336 | 0.4658 | 0.4744 | 0.5623 | 0.7169 | 0.4658 |
| MFCC | Random Forest | 102 | 24 | 0.4337 | 0.6092 | 0.5797 | 0.4884 | 0.5080 | 0.5888 | 0.7205 | 0.4884 |
| MFCC | Logistic Regression | 102 | 24 | 0.4435 | 0.4903 | 0.4675 | 0.5189 | 0.4668 | 0.5039 | 0.6860 | 0.5189 |
| MFCC | Decision Tree | 102 | 24 | 0.4136 | 0.4830 | 0.4375 | 0.4605 | 0.4377 | 0.4974 | 0.6227 | 0.4605 |
| MFCC | Stacking | 102 | 24 | 0.5312 | 0.5510 | 0.5151 | 0.5660 | 0.5260 | 0.5593 | 0.7283 | 0.5660 |
| MFCC | CNN-LSTM | 39 | 24 | 0.5123 | 0.5170 | 0.4771 | 0.4817 | 0.4716 | 0.5248 | 0.6847 | 0.4817 |
| MFCC | CNN-BiLSTM-Attention | 39 | 24 | 0.5287 | 0.5218 | 0.4952 | 0.4825 | 0.4823 | 0.5265 | 0.6737 | 0.4825 |
| MFCC | TempoBoostNet | 39 | 24 | 0.4699 | 0.5704 | 0.4885 | 0.4659 | 0.4732 | 0.5588 | 0.6990 | 0.4659 |
| PLP | XGBoost | 102 | 24 | 0.5084 | 0.5801 | 0.5209 | 0.5364 | 0.5273 | 0.5834 | 0.7232 | 0.5364 |
| PLP | SVM | 102 | 24 | 0.5196 | 0.6189 | 0.5625 | 0.4915 | 0.5047 | 0.5901 | 0.7127 | 0.4915 |
| PLP | Random Forest | 102 | 24 | 0.4559 | 0.5995 | 0.5282 | 0.4558 | 0.4653 | 0.5697 | 0.7176 | 0.4558 |
| PLP | Logistic Regression | 102 | 24 | 0.4739 | 0.4879 | 0.4627 | 0.5164 | 0.4666 | 0.4990 | 0.6913 | 0.5164 |
| PLP | Decision Tree | 102 | 24 | 0.4494 | 0.4757 | 0.4147 | 0.4217 | 0.4127 | 0.4903 | 0.5775 | 0.4217 |
| PLP | Stacking | 102 | 24 | 0.5002 | 0.5316 | 0.4920 | 0.5319 | 0.4997 | 0.5414 | 0.7344 | 0.5319 |
| PLP | CNN-LSTM | 39 | 24 | 0.5442 | 0.5073 | 0.4591 | 0.4882 | 0.4678 | 0.5141 | 0.6904 | 0.4882 |
| PLP | CNN-BiLSTM-Attention | 39 | 24 | 0.5133 | 0.5583 | 0.4877 | 0.4835 | 0.4795 | 0.5466 | 0.6733 | 0.4835 |
| PLP | TempoBoostNet | 39 | 24 | 0.4934 | 0.5583 | 0.4800 | 0.4500 | 0.4578 | 0.5410 | 0.6763 | 0.4500 |
| MFCC+PLP | XGBoost | 180 | 24 | 0.5016 | 0.5485 | 0.4843 | 0.4846 | 0.4844 | 0.5480 | 0.7218 | 0.4846 |
| MFCC+PLP | SVM | 180 | 24 | 0.5169 | 0.6092 | 0.5600 | 0.4817 | 0.4964 | 0.5812 | 0.7182 | 0.4817 |
| MFCC+PLP | Random Forest | 180 | 24 | 0.4858 | 0.5947 | 0.5395 | 0.4641 | 0.4778 | 0.5699 | 0.7207 | 0.4641 |
| MFCC+PLP | Logistic Regression | 180 | 24 | 0.4689 | 0.5194 | 0.4873 | 0.5415 | 0.4926 | 0.5311 | 0.7016 | 0.5415 |
| MFCC+PLP | Decision Tree | 180 | 24 | 0.4530 | 0.4660 | 0.4099 | 0.4215 | 0.4082 | 0.4790 | 0.5545 | 0.4215 |
| MFCC+PLP | Stacking | 180 | 24 | 0.5445 | 0.5388 | 0.4989 | 0.5413 | 0.5084 | 0.5477 | 0.7305 | 0.5413 |
| MFCC+PLP | CNN-LSTM | 78 | 24 | 0.5723 | 0.5316 | 0.4801 | 0.4824 | 0.4752 | 0.5371 | 0.7132 | 0.4824 |
| MFCC+PLP | CNN-BiLSTM-Attention | 78 | 24 | 0.5111 | 0.5243 | 0.4644 | 0.4879 | 0.4718 | 0.5294 | 0.6682 | 0.4879 |
| MFCC+PLP | TempoBoostNet | 78 | 24 | 0.4855 | 0.5558 | 0.4661 | 0.4513 | 0.4561 | 0.5476 | 0.6875 | 0.4513 |

### Hyperparameters selected on the validation set
| feature_set | model | selected_params |
| --- | --- | --- |
| MFCC | XGBoost | {"max_depth": 3, "n_estimators": 428} |
| MFCC | SVM | {"C": 1.0} |
| MFCC | Random Forest | {"max_depth": 8, "min_samples_leaf": 2} |
| MFCC | Logistic Regression | {"C": 0.01} |
| MFCC | Decision Tree | {"max_depth": null, "min_samples_leaf": 10} |
| MFCC | Stacking | {} |
| MFCC | CNN-LSTM | {} |
| MFCC | CNN-BiLSTM-Attention | {} |
| MFCC | TempoBoostNet | {"architecture": {"hidden_units": 128, "n_layers": 2, "dropout": 0.6, "inter_layer_dropout": 0.3, "l2_kernel": 0.02, "dense_units": 32, "auxiliary_units": 16, "xgboost_representation": "sum", "xgboost_auxiliary": "dense"}, "xgboost": {"n_estimators": 500, "max_depth": 6, "subsample": 0.8, "learning_rate": 0.05, "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss", "tree_method": "hist", "random_state": 42, "n_jobs": -1}, "best_epoch": 32} |
| PLP | XGBoost | {"max_depth": 3, "n_estimators": 397} |
| PLP | SVM | {"C": 1.0} |
| PLP | Random Forest | {"max_depth": 8, "min_samples_leaf": 2} |
| PLP | Logistic Regression | {"C": 0.01} |
| PLP | Decision Tree | {"max_depth": 10, "min_samples_leaf": 5} |
| PLP | Stacking | {} |
| PLP | CNN-LSTM | {} |
| PLP | CNN-BiLSTM-Attention | {} |
| PLP | TempoBoostNet | {"architecture": {"hidden_units": 128, "n_layers": 2, "dropout": 0.6, "inter_layer_dropout": 0.3, "l2_kernel": 0.02, "dense_units": 32, "auxiliary_units": 16, "xgboost_representation": "sum", "xgboost_auxiliary": "dense"}, "xgboost": {"n_estimators": 500, "max_depth": 6, "subsample": 0.8, "learning_rate": 0.05, "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss", "tree_method": "hist", "random_state": 42, "n_jobs": -1}, "best_epoch": 35} |
| MFCC+PLP | XGBoost | {"max_depth": 3, "n_estimators": 486} |
| MFCC+PLP | SVM | {"C": 0.5} |
| MFCC+PLP | Random Forest | {"max_depth": 8, "min_samples_leaf": 2} |
| MFCC+PLP | Logistic Regression | {"C": 0.1} |
| MFCC+PLP | Decision Tree | {"max_depth": 8, "min_samples_leaf": 5} |
| MFCC+PLP | Stacking | {} |
| MFCC+PLP | CNN-LSTM | {} |
| MFCC+PLP | CNN-BiLSTM-Attention | {} |
| MFCC+PLP | TempoBoostNet | {"architecture": {"hidden_units": 128, "n_layers": 2, "dropout": 0.6, "inter_layer_dropout": 0.3, "l2_kernel": 0.02, "dense_units": 32, "auxiliary_units": 16, "xgboost_representation": "sum", "xgboost_auxiliary": "dense"}, "xgboost": {"n_estimators": 500, "max_depth": 6, "subsample": 0.8, "learning_rate": 0.05, "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss", "tree_method": "hist", "random_state": 42, "n_jobs": -1}, "best_epoch": 52} |

## 6. Per-class precision, recall, F1 and one-vs-rest ROC-AUC (test set)
| feature_set | model | test_CONTROL_precision | test_CONTROL_recall | test_CONTROL_f1 | test_CONTROL_roc_auc | test_MCI_precision | test_MCI_recall | test_MCI_f1 | test_MCI_roc_auc | test_ADRD_precision | test_ADRD_recall | test_ADRD_f1 | test_ADRD_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | XGBoost | 0.6840 | 0.6332 | 0.6576 | 0.6628 | 0.3538 | 0.4510 | 0.3966 | 0.8037 | 0.5037 | 0.5152 | 0.5094 | 0.7030 |
| MFCC | SVM | 0.6258 | 0.8472 | 0.7199 | 0.6660 | 0.4333 | 0.2549 | 0.3210 | 0.8154 | 0.5417 | 0.2955 | 0.3824 | 0.6693 |
| MFCC | Random Forest | 0.6307 | 0.7904 | 0.7016 | 0.6574 | 0.5455 | 0.2353 | 0.3288 | 0.8154 | 0.5631 | 0.4394 | 0.4936 | 0.6888 |
| MFCC | Logistic Regression | 0.6835 | 0.4716 | 0.5581 | 0.6519 | 0.2844 | 0.6078 | 0.3875 | 0.7707 | 0.4345 | 0.4773 | 0.4549 | 0.6354 |
| MFCC | Decision Tree | 0.6310 | 0.5153 | 0.5673 | 0.5860 | 0.2234 | 0.4118 | 0.2897 | 0.6537 | 0.4580 | 0.4545 | 0.4563 | 0.6284 |
| MFCC | Stacking | 0.6949 | 0.5371 | 0.6059 | 0.6734 | 0.3605 | 0.6078 | 0.4526 | 0.8239 | 0.4899 | 0.5530 | 0.5196 | 0.6876 |
| MFCC | CNN-LSTM | 0.6818 | 0.5240 | 0.5926 | 0.6444 | 0.3396 | 0.3529 | 0.3462 | 0.7555 | 0.4098 | 0.5682 | 0.4762 | 0.6542 |
| MFCC | CNN-BiLSTM-Attention | 0.6492 | 0.5415 | 0.5905 | 0.6231 | 0.4286 | 0.3529 | 0.3871 | 0.7393 | 0.4078 | 0.5530 | 0.4695 | 0.6588 |
| MFCC | TempoBoostNet | 0.6486 | 0.7336 | 0.6885 | 0.6686 | 0.3514 | 0.2549 | 0.2955 | 0.7730 | 0.4655 | 0.4091 | 0.4355 | 0.6554 |
| PLP | XGBoost | 0.6804 | 0.6507 | 0.6652 | 0.6705 | 0.3710 | 0.4510 | 0.4071 | 0.8003 | 0.5115 | 0.5076 | 0.5095 | 0.6986 |
| PLP | SVM | 0.6457 | 0.8515 | 0.7345 | 0.6688 | 0.4667 | 0.2745 | 0.3457 | 0.8092 | 0.5750 | 0.3485 | 0.4340 | 0.6600 |
| PLP | Random Forest | 0.6254 | 0.8166 | 0.7083 | 0.6598 | 0.4000 | 0.1569 | 0.2254 | 0.8004 | 0.5591 | 0.3939 | 0.4622 | 0.6926 |
| PLP | Logistic Regression | 0.6626 | 0.4716 | 0.5510 | 0.6571 | 0.3010 | 0.6078 | 0.4026 | 0.7752 | 0.4247 | 0.4697 | 0.4460 | 0.6416 |
| PLP | Decision Tree | 0.6237 | 0.5284 | 0.5721 | 0.5918 | 0.1687 | 0.2745 | 0.2090 | 0.5119 | 0.4519 | 0.4621 | 0.4569 | 0.6287 |
| PLP | Stacking | 0.6836 | 0.5284 | 0.5961 | 0.6882 | 0.3253 | 0.5294 | 0.4030 | 0.8235 | 0.4671 | 0.5379 | 0.5000 | 0.6916 |
| PLP | CNN-LSTM | 0.6287 | 0.5546 | 0.5893 | 0.6549 | 0.3158 | 0.4706 | 0.3780 | 0.7830 | 0.4328 | 0.4394 | 0.4361 | 0.6334 |
| PLP | CNN-BiLSTM-Attention | 0.6288 | 0.7249 | 0.6734 | 0.6263 | 0.3509 | 0.3922 | 0.3704 | 0.7481 | 0.4835 | 0.3333 | 0.3946 | 0.6456 |
| PLP | TempoBoostNet | 0.6264 | 0.7467 | 0.6813 | 0.6362 | 0.3714 | 0.2549 | 0.3023 | 0.7654 | 0.4423 | 0.3485 | 0.3898 | 0.6272 |
| MFCC+PLP | XGBoost | 0.6379 | 0.6463 | 0.6421 | 0.6627 | 0.3462 | 0.3529 | 0.3495 | 0.8056 | 0.4688 | 0.4545 | 0.4615 | 0.6970 |
| MFCC+PLP | SVM | 0.6283 | 0.8341 | 0.7167 | 0.6708 | 0.4643 | 0.2549 | 0.3291 | 0.8123 | 0.5875 | 0.3561 | 0.4434 | 0.6715 |
| MFCC+PLP | Random Forest | 0.6233 | 0.7948 | 0.6987 | 0.6644 | 0.4545 | 0.1961 | 0.2740 | 0.8114 | 0.5408 | 0.4015 | 0.4609 | 0.6863 |
| MFCC+PLP | Logistic Regression | 0.6879 | 0.5197 | 0.5920 | 0.6675 | 0.3107 | 0.6275 | 0.4156 | 0.7874 | 0.4632 | 0.4773 | 0.4701 | 0.6498 |
| MFCC+PLP | Decision Tree | 0.6089 | 0.5371 | 0.5708 | 0.5537 | 0.1910 | 0.3333 | 0.2429 | 0.5261 | 0.4298 | 0.3939 | 0.4111 | 0.5836 |
| MFCC+PLP | Stacking | 0.6796 | 0.5371 | 0.6000 | 0.6831 | 0.3373 | 0.5490 | 0.4179 | 0.8232 | 0.4797 | 0.5379 | 0.5071 | 0.6851 |
| MFCC+PLP | CNN-LSTM | 0.6811 | 0.5502 | 0.6087 | 0.6721 | 0.3265 | 0.3137 | 0.3200 | 0.8000 | 0.4326 | 0.5833 | 0.4968 | 0.6676 |
| MFCC+PLP | CNN-BiLSTM-Attention | 0.6542 | 0.6114 | 0.6321 | 0.6293 | 0.3151 | 0.4510 | 0.3710 | 0.7367 | 0.4240 | 0.4015 | 0.4125 | 0.6384 |
| MFCC+PLP | TempoBoostNet | 0.6478 | 0.6987 | 0.6723 | 0.6438 | 0.2973 | 0.2157 | 0.2500 | 0.7746 | 0.4531 | 0.4394 | 0.4462 | 0.6442 |

## 7. Best model per feature set (selected by validation Macro-F1)
| feature_set | model | n_features | n_auxiliary | val_macro_f1 | test_accuracy | test_precision_macro | test_recall_macro | test_macro_f1 | test_f1_weighted | test_roc_auc | test_balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC+PLP | CNN-LSTM | 78 | 24 | 0.5723 | 0.5316 | 0.4801 | 0.4824 | 0.4752 | 0.5371 | 0.7132 | 0.4824 |
| PLP | CNN-LSTM | 39 | 24 | 0.5442 | 0.5073 | 0.4591 | 0.4882 | 0.4678 | 0.5141 | 0.6904 | 0.4882 |
| MFCC | Stacking | 102 | 24 | 0.5312 | 0.5510 | 0.5151 | 0.5660 | 0.5260 | 0.5593 | 0.7283 | 0.5660 |

## 8. Overall best model (selected by validation Macro-F1)
**MFCC+PLP + CNN-LSTM** (validation Macro-F1 0.5723). Test results: accuracy 0.5316, macro precision 0.4801, macro recall 0.4824, Macro-F1 0.4752, weighted F1 0.5371, macro ROC-AUC 0.7132, balanced accuracy 0.4824.

Confusion matrix (test set):

|  | predicted CONTROL | predicted MCI | predicted ADRD |
| --- | --- | --- | --- |
| true CONTROL | 126 | 20 | 83 |
| true MCI | 17 | 16 | 18 |
| true ADRD | 42 | 13 | 77 |

Classification report (test set):

| class | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| CONTROL | 0.6811 | 0.5502 | 0.6087 | 229 |
| MCI | 0.3265 | 0.3137 | 0.3200 | 51 |
| ADRD | 0.4326 | 0.5833 | 0.4968 | 132 |
| macro average | 0.4801 | 0.4824 | 0.4752 | 412 |
| weighted average | 0.5576 | 0.5316 | 0.5371 | 412 |

### Accuracy per corpus (overall best model, test set)
Corpus is not a model input, but recording conditions differ between corpora and some corpora contain only one class, so this table helps to spot recording-source effects.

| corpus | recordings | accuracy |
| --- | --- | --- |
| wls | 165 | 0.5758 |
| pitt | 110 | 0.6364 |
| ivanova | 79 | 0.4430 |
| vas | 14 | 0.2143 |
| lu | 14 | 0.2857 |
| delaware | 13 | 0.2308 |
| ye | 9 | 0.5556 |
| baycrest | 4 | 0.7500 |
| hopkins | 4 | 0.2500 |

## 9. PCA model-performance experiments
Top two models per feature set by validation Macro-F1, retrained with PCA keeping 90 % and 95 % of the variance (scaler and PCA fitted on the training partition only; frame-level PCA of the acoustic channels for sequence models). Test values are reported for comparison only.

### Original features vs PCA 90%
| feature_set | model | original_inputs | pca_components | val_macro_f1_original | val_macro_f1_PCA 90% | val_macro_f1_change | val_roc_auc_original | val_roc_auc_PCA 90% | test_macro_f1_original | test_macro_f1_PCA 90% | test_roc_auc_original | test_roc_auc_PCA 90% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC+PLP | CNN-LSTM | 78 | 37 | 0.5723 | 0.5618 | -0.0105 | 0.7388 | 0.7216 | 0.4752 | 0.4877 | 0.7132 | 0.6894 |
| MFCC+PLP | Stacking | 180 | 54 | 0.5445 | 0.5172 | -0.0273 | 0.7462 | 0.7339 | 0.5084 | 0.5000 | 0.7305 | 0.7071 |
| PLP | CNN-LSTM | 39 | 28 | 0.5442 | 0.5740 | 0.0299 | 0.7122 | 0.7373 | 0.4678 | 0.4713 | 0.6904 | 0.6824 |
| MFCC | Stacking | 102 | 43 | 0.5312 | 0.4419 | -0.0893 | 0.7475 | 0.6856 | 0.5260 | 0.4808 | 0.7283 | 0.6997 |
| MFCC | CNN-BiLSTM-Attention | 39 | 29 | 0.5287 | 0.5888 | 0.0600 | 0.7204 | 0.7553 | 0.4823 | 0.4977 | 0.6737 | 0.7141 |
| PLP | SVM | 102 | 44 | 0.5196 | 0.5310 | 0.0113 | 0.7524 | 0.7168 | 0.5047 | 0.4621 | 0.7127 | 0.6816 |

### Original features vs PCA 95%
| feature_set | model | original_inputs | pca_components | val_macro_f1_original | val_macro_f1_PCA 95% | val_macro_f1_change | val_roc_auc_original | val_roc_auc_PCA 95% | test_macro_f1_original | test_macro_f1_PCA 95% | test_roc_auc_original | test_roc_auc_PCA 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC+PLP | CNN-LSTM | 78 | 46 | 0.5723 | 0.5010 | -0.0713 | 0.7388 | 0.6998 | 0.4752 | 0.4827 | 0.7132 | 0.6878 |
| MFCC+PLP | Stacking | 180 | 74 | 0.5445 | 0.5125 | -0.0321 | 0.7462 | 0.7418 | 0.5084 | 0.4906 | 0.7305 | 0.7019 |
| PLP | CNN-LSTM | 39 | 32 | 0.5442 | 0.5089 | -0.0353 | 0.7122 | 0.6920 | 0.4678 | 0.4958 | 0.6904 | 0.6944 |
| MFCC | Stacking | 102 | 56 | 0.5312 | 0.4750 | -0.0563 | 0.7475 | 0.7067 | 0.5260 | 0.4838 | 0.7283 | 0.6986 |
| MFCC | CNN-BiLSTM-Attention | 39 | 33 | 0.5287 | 0.4925 | -0.0362 | 0.7204 | 0.6807 | 0.4823 | 0.4822 | 0.6737 | 0.6845 |
| PLP | SVM | 102 | 56 | 0.5196 | 0.5107 | -0.0090 | 0.7524 | 0.7237 | 0.5047 | 0.4769 | 0.7127 | 0.6957 |

## Comparison and interpretation
- Mean test Macro-F1 over the 9 models: FS-A MFCC = 0.485, FS-B PLP = 0.476, FS-C MFCC+PLP = 0.475. On average, **MFCC** features gave the highest value.
- Mean test Macro-F1 by model family: classical = 0.482, deep (CNN-LSTM, CNN-BiLSTM-Attention) = 0.475, TempoBoostNet = 0.462.
- Mean test recall per class over all configurations: CONTROL = 0.637, MCI = 0.379, ADRD = 0.450. MCI is usually the hardest class because its speech changes are subtler.
- The selected overall model has validation Macro-F1 0.572 and test Macro-F1 0.475 (difference +0.097); a large positive difference would indicate that validation-based selection was optimistic.
- PCA 90%: validation Macro-F1 was higher than with the original features in 3 of 6 selected configurations (mean change -0.004). PCA is not claimed to help unless this number supports it.
- PCA 95%: validation Macro-F1 was higher than with the original features in 0 of 6 selected configurations (mean change -0.040). PCA is not claimed to help unless this number supports it.
- Accuracy is influenced by the class imbalance (CONTROL is the largest class), so Macro-F1, balanced accuracy and ROC-AUC are the more informative metrics for comparing models.
