# Classification Report - Three-class Speech Classification (CONTROL / MCI / ADRD)
_Generated automatically on 2026-12-09 12:54 from the notebook results._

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
| train | 1411 | 776 (55.0%) | 184 (13.0%) | 451 (32.0%) |
| val | 235 | 135 (57.4%) | 33 (14.0%) | 67 (28.5%) |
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
| MFCC | XGBoost | 102 | 24 | 0.5547 | 0.5704 | 0.5252 | 0.5346 | 0.5292 | 0.5734 | 0.7305 | 0.5346 |
| MFCC | SVM | 102 | 24 | 0.5888 | 0.6068 | 0.5375 | 0.4810 | 0.4893 | 0.5775 | 0.7319 | 0.4810 |
| MFCC | Random Forest | 102 | 24 | 0.5068 | 0.6044 | 0.5760 | 0.4988 | 0.5188 | 0.5901 | 0.7230 | 0.4988 |
| MFCC | Logistic Regression | 102 | 24 | 0.4755 | 0.4903 | 0.4645 | 0.5117 | 0.4627 | 0.5052 | 0.6975 | 0.5117 |
| MFCC | Decision Tree | 102 | 24 | 0.4661 | 0.4757 | 0.4283 | 0.4522 | 0.4330 | 0.4857 | 0.6134 | 0.4522 |
| MFCC | Stacking | 102 | 24 | 0.5631 | 0.5680 | 0.5334 | 0.5914 | 0.5468 | 0.5753 | 0.7394 | 0.5914 |
| MFCC | CNN-LSTM | 39 | 24 | 0.5224 | 0.5728 | 0.4992 | 0.4810 | 0.4825 | 0.5555 | 0.6947 | 0.4810 |
| MFCC | CNN-BiLSTM-Attention | 39 | 24 | 0.5186 | 0.5752 | 0.5106 | 0.4969 | 0.4991 | 0.5628 | 0.6898 | 0.4969 |
| MFCC | TempoBoostNet | 39 | 24 | 0.4694 | 0.5922 | 0.5081 | 0.4824 | 0.4902 | 0.5821 | 0.7191 | 0.4824 |
| PLP | XGBoost | 102 | 24 | 0.5591 | 0.6068 | 0.5552 | 0.5404 | 0.5467 | 0.6052 | 0.7396 | 0.5404 |
| PLP | SVM | 102 | 24 | 0.5427 | 0.6141 | 0.5592 | 0.5017 | 0.5133 | 0.5879 | 0.7126 | 0.5017 |
| PLP | Random Forest | 102 | 24 | 0.5269 | 0.5874 | 0.5185 | 0.4638 | 0.4756 | 0.5657 | 0.7200 | 0.4638 |
| PLP | Logistic Regression | 102 | 24 | 0.4743 | 0.5097 | 0.4762 | 0.5265 | 0.4839 | 0.5197 | 0.6901 | 0.5265 |
| PLP | Decision Tree | 102 | 24 | 0.4079 | 0.4223 | 0.4048 | 0.4415 | 0.4005 | 0.4339 | 0.5935 | 0.4415 |
| PLP | Stacking | 102 | 24 | 0.5715 | 0.5728 | 0.5370 | 0.5874 | 0.5499 | 0.5799 | 0.7401 | 0.5874 |
| PLP | CNN-LSTM | 39 | 24 | 0.5610 | 0.5558 | 0.4861 | 0.5066 | 0.4897 | 0.5546 | 0.6944 | 0.5066 |
| PLP | CNN-BiLSTM-Attention | 39 | 24 | 0.5100 | 0.5874 | 0.5121 | 0.4835 | 0.4864 | 0.5652 | 0.7006 | 0.4835 |
| PLP | TempoBoostNet | 39 | 24 | 0.4399 | 0.5583 | 0.4668 | 0.4487 | 0.4537 | 0.5492 | 0.6802 | 0.4487 |
| MFCC+PLP | XGBoost | 180 | 24 | 0.5700 | 0.6165 | 0.5436 | 0.4930 | 0.5049 | 0.5993 | 0.7426 | 0.4930 |
| MFCC+PLP | SVM | 180 | 24 | 0.5743 | 0.6141 | 0.5548 | 0.4990 | 0.5126 | 0.5928 | 0.7246 | 0.4990 |
| MFCC+PLP | Random Forest | 180 | 24 | 0.4943 | 0.5971 | 0.5470 | 0.4685 | 0.4834 | 0.5719 | 0.7312 | 0.4685 |
| MFCC+PLP | Logistic Regression | 180 | 24 | 0.4772 | 0.5291 | 0.4934 | 0.5502 | 0.5024 | 0.5385 | 0.6971 | 0.5502 |
| MFCC+PLP | Decision Tree | 180 | 24 | 0.4248 | 0.4150 | 0.4018 | 0.4388 | 0.3968 | 0.4171 | 0.5666 | 0.4388 |
| MFCC+PLP | Stacking | 180 | 24 | 0.5559 | 0.5631 | 0.5307 | 0.5896 | 0.5439 | 0.5701 | 0.7353 | 0.5896 |
| MFCC+PLP | CNN-LSTM | 78 | 24 | 0.5173 | 0.5655 | 0.5114 | 0.4924 | 0.4973 | 0.5655 | 0.6973 | 0.4924 |
| MFCC+PLP | CNN-BiLSTM-Attention | 78 | 24 | 0.4904 | 0.4951 | 0.4543 | 0.4863 | 0.4591 | 0.5067 | 0.6752 | 0.4863 |
| MFCC+PLP | TempoBoostNet | 78 | 24 | 0.4530 | 0.5218 | 0.4330 | 0.4215 | 0.4252 | 0.5159 | 0.6724 | 0.4215 |

### Hyperparameters selected on the validation set
| feature_set | model | selected_params |
| --- | --- | --- |
| MFCC | XGBoost | {"max_depth": 3, "n_estimators": 499} |
| MFCC | SVM | {"C": 2.0} |
| MFCC | Random Forest | {"max_depth": 8, "min_samples_leaf": 2} |
| MFCC | Logistic Regression | {"C": 0.1} |
| MFCC | Decision Tree | {"max_depth": null, "min_samples_leaf": 10} |
| MFCC | Stacking | {} |
| MFCC | CNN-LSTM | {} |
| MFCC | CNN-BiLSTM-Attention | {} |
| MFCC | TempoBoostNet | {"architecture": {"hidden_units": 128, "n_layers": 2, "dropout": 0.6, "inter_layer_dropout": 0.3, "l2_kernel": 0.02, "dense_units": 32, "auxiliary_units": 16, "xgboost_representation": "sum", "xgboost_auxiliary": "dense"}, "xgboost": {"n_estimators": 500, "max_depth": 6, "subsample": 0.8, "learning_rate": 0.05, "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss", "tree_method": "hist", "random_state": 42, "n_jobs": -1}, "best_epoch": 29} |
| PLP | XGBoost | {"max_depth": 4, "n_estimators": 327} |
| PLP | SVM | {"C": 2.0} |
| PLP | Random Forest | {"max_depth": 8, "min_samples_leaf": 2} |
| PLP | Logistic Regression | {"C": 0.01} |
| PLP | Decision Tree | {"max_depth": null, "min_samples_leaf": 10} |
| PLP | Stacking | {} |
| PLP | CNN-LSTM | {} |
| PLP | CNN-BiLSTM-Attention | {} |
| PLP | TempoBoostNet | {"architecture": {"hidden_units": 128, "n_layers": 2, "dropout": 0.6, "inter_layer_dropout": 0.3, "l2_kernel": 0.02, "dense_units": 32, "auxiliary_units": 16, "xgboost_representation": "sum", "xgboost_auxiliary": "dense"}, "xgboost": {"n_estimators": 500, "max_depth": 6, "subsample": 0.8, "learning_rate": 0.05, "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss", "tree_method": "hist", "random_state": 42, "n_jobs": -1}, "best_epoch": 25} |
| MFCC+PLP | XGBoost | {"max_depth": 6, "n_estimators": 249} |
| MFCC+PLP | SVM | {"C": 2.0} |
| MFCC+PLP | Random Forest | {"max_depth": 8, "min_samples_leaf": 2} |
| MFCC+PLP | Logistic Regression | {"C": 1.0} |
| MFCC+PLP | Decision Tree | {"max_depth": 8, "min_samples_leaf": 5} |
| MFCC+PLP | Stacking | {} |
| MFCC+PLP | CNN-LSTM | {} |
| MFCC+PLP | CNN-BiLSTM-Attention | {} |
| MFCC+PLP | TempoBoostNet | {"architecture": {"hidden_units": 128, "n_layers": 2, "dropout": 0.6, "inter_layer_dropout": 0.3, "l2_kernel": 0.02, "dense_units": 32, "auxiliary_units": 16, "xgboost_representation": "sum", "xgboost_auxiliary": "dense"}, "xgboost": {"n_estimators": 500, "max_depth": 6, "subsample": 0.8, "learning_rate": 0.05, "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss", "tree_method": "hist", "random_state": 42, "n_jobs": -1}, "best_epoch": 17} |

## 6. Per-class precision, recall, F1 and one-vs-rest ROC-AUC (test set)
| feature_set | model | test_CONTROL_precision | test_CONTROL_recall | test_CONTROL_f1 | test_CONTROL_roc_auc | test_MCI_precision | test_MCI_recall | test_MCI_f1 | test_MCI_roc_auc | test_ADRD_precision | test_ADRD_recall | test_ADRD_f1 | test_ADRD_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | XGBoost | 0.6744 | 0.6332 | 0.6532 | 0.6776 | 0.4364 | 0.4706 | 0.4528 | 0.8310 | 0.4648 | 0.5000 | 0.4818 | 0.6830 |
| MFCC | SVM | 0.6391 | 0.8428 | 0.7269 | 0.6845 | 0.4000 | 0.2745 | 0.3256 | 0.8312 | 0.5733 | 0.3258 | 0.4155 | 0.6799 |
| MFCC | Random Forest | 0.6421 | 0.7598 | 0.6960 | 0.6520 | 0.5600 | 0.2745 | 0.3684 | 0.8207 | 0.5259 | 0.4621 | 0.4919 | 0.6965 |
| MFCC | Logistic Regression | 0.6647 | 0.4847 | 0.5606 | 0.6617 | 0.2632 | 0.5882 | 0.3636 | 0.7887 | 0.4656 | 0.4621 | 0.4639 | 0.6422 |
| MFCC | Decision Tree | 0.5990 | 0.5022 | 0.5463 | 0.5695 | 0.2439 | 0.3922 | 0.3008 | 0.6454 | 0.4420 | 0.4621 | 0.4519 | 0.6252 |
| MFCC | Stacking | 0.7095 | 0.5546 | 0.6225 | 0.6934 | 0.3908 | 0.6667 | 0.4928 | 0.8363 | 0.5000 | 0.5530 | 0.5252 | 0.6885 |
| MFCC | CNN-LSTM | 0.6341 | 0.7642 | 0.6931 | 0.6605 | 0.3750 | 0.3529 | 0.3636 | 0.7528 | 0.4886 | 0.3258 | 0.3909 | 0.6709 |
| MFCC | CNN-BiLSTM-Attention | 0.6391 | 0.7424 | 0.6869 | 0.6564 | 0.4082 | 0.3922 | 0.4000 | 0.7547 | 0.4845 | 0.3561 | 0.4105 | 0.6582 |
| MFCC | TempoBoostNet | 0.6800 | 0.7424 | 0.7098 | 0.6940 | 0.3636 | 0.2353 | 0.2857 | 0.7966 | 0.4806 | 0.4697 | 0.4751 | 0.6665 |
| PLP | XGBoost | 0.6897 | 0.6987 | 0.6941 | 0.6913 | 0.4651 | 0.3922 | 0.4255 | 0.8248 | 0.5109 | 0.5303 | 0.5204 | 0.7025 |
| PLP | SVM | 0.6486 | 0.8384 | 0.7314 | 0.6704 | 0.4857 | 0.3333 | 0.3953 | 0.8124 | 0.5432 | 0.3333 | 0.4131 | 0.6550 |
| PLP | Random Forest | 0.6281 | 0.7817 | 0.6965 | 0.6572 | 0.4074 | 0.2157 | 0.2821 | 0.8159 | 0.5200 | 0.3939 | 0.4483 | 0.6870 |
| PLP | Logistic Regression | 0.6591 | 0.5066 | 0.5728 | 0.6475 | 0.3125 | 0.5882 | 0.4082 | 0.7818 | 0.4571 | 0.4848 | 0.4706 | 0.6410 |
| PLP | Decision Tree | 0.5986 | 0.3843 | 0.4681 | 0.5538 | 0.2330 | 0.4706 | 0.3117 | 0.6386 | 0.3827 | 0.4697 | 0.4218 | 0.5882 |
| PLP | Stacking | 0.7111 | 0.5590 | 0.6259 | 0.6948 | 0.4000 | 0.6275 | 0.4885 | 0.8302 | 0.5000 | 0.5758 | 0.5352 | 0.6953 |
| PLP | CNN-LSTM | 0.6681 | 0.6856 | 0.6767 | 0.6931 | 0.3243 | 0.4706 | 0.3840 | 0.7535 | 0.4660 | 0.3636 | 0.4085 | 0.6365 |
| PLP | CNN-BiLSTM-Attention | 0.6399 | 0.7991 | 0.7107 | 0.6779 | 0.3778 | 0.3333 | 0.3542 | 0.7636 | 0.5185 | 0.3182 | 0.3944 | 0.6603 |
| PLP | TempoBoostNet | 0.6571 | 0.7031 | 0.6793 | 0.6482 | 0.3030 | 0.1961 | 0.2381 | 0.7635 | 0.4403 | 0.4470 | 0.4436 | 0.6289 |
| MFCC+PLP | XGBoost | 0.6691 | 0.7860 | 0.7229 | 0.6846 | 0.4231 | 0.2157 | 0.2857 | 0.8332 | 0.5385 | 0.4773 | 0.5060 | 0.7101 |
| MFCC+PLP | SVM | 0.6493 | 0.8166 | 0.7234 | 0.6770 | 0.4545 | 0.2941 | 0.3571 | 0.8281 | 0.5604 | 0.3864 | 0.4574 | 0.6688 |
| MFCC+PLP | Random Forest | 0.6259 | 0.8035 | 0.7036 | 0.6716 | 0.4783 | 0.2157 | 0.2973 | 0.8339 | 0.5368 | 0.3864 | 0.4493 | 0.6880 |
| MFCC+PLP | Logistic Regression | 0.6813 | 0.5415 | 0.6034 | 0.6628 | 0.3333 | 0.6471 | 0.4400 | 0.7846 | 0.4656 | 0.4621 | 0.4639 | 0.6440 |
| MFCC+PLP | Decision Tree | 0.5714 | 0.3319 | 0.4199 | 0.5118 | 0.2558 | 0.4314 | 0.3212 | 0.6168 | 0.3782 | 0.5530 | 0.4492 | 0.5711 |
| MFCC+PLP | Stacking | 0.7045 | 0.5415 | 0.6123 | 0.6890 | 0.3908 | 0.6667 | 0.4928 | 0.8342 | 0.4966 | 0.5606 | 0.5267 | 0.6827 |
| MFCC+PLP | CNN-LSTM | 0.6759 | 0.6376 | 0.6562 | 0.6932 | 0.4054 | 0.2941 | 0.3409 | 0.7449 | 0.4528 | 0.5455 | 0.4948 | 0.6538 |
| MFCC+PLP | CNN-BiLSTM-Attention | 0.6573 | 0.5109 | 0.5749 | 0.6464 | 0.2857 | 0.4706 | 0.3556 | 0.7590 | 0.4200 | 0.4773 | 0.4468 | 0.6202 |
| MFCC+PLP | TempoBoostNet | 0.6318 | 0.6594 | 0.6453 | 0.6515 | 0.2703 | 0.1961 | 0.2273 | 0.7401 | 0.3971 | 0.4091 | 0.4030 | 0.6256 |

## 7. Best model per feature set (selected by validation Macro-F1)
| feature_set | model | n_features | n_auxiliary | val_macro_f1 | test_accuracy | test_precision_macro | test_recall_macro | test_macro_f1 | test_f1_weighted | test_roc_auc | test_balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | SVM | 102 | 24 | 0.5888 | 0.6068 | 0.5375 | 0.4810 | 0.4893 | 0.5775 | 0.7319 | 0.4810 |
| MFCC+PLP | SVM | 180 | 24 | 0.5743 | 0.6141 | 0.5548 | 0.4990 | 0.5126 | 0.5928 | 0.7246 | 0.4990 |
| PLP | Stacking | 102 | 24 | 0.5715 | 0.5728 | 0.5370 | 0.5874 | 0.5499 | 0.5799 | 0.7401 | 0.5874 |

## 8. Overall best model (selected by validation Macro-F1)
**MFCC + SVM** (validation Macro-F1 0.5888). Test results: accuracy 0.6068, macro precision 0.5375, macro recall 0.4810, Macro-F1 0.4893, weighted F1 0.5775, macro ROC-AUC 0.7319, balanced accuracy 0.4810.

Confusion matrix (test set):

|  | predicted CONTROL | predicted MCI | predicted ADRD |
| --- | --- | --- | --- |
| true CONTROL | 193 | 11 | 25 |
| true MCI | 30 | 14 | 7 |
| true ADRD | 79 | 10 | 43 |

Classification report (test set):

| class | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| CONTROL | 0.6391 | 0.8428 | 0.7269 | 229 |
| MCI | 0.4000 | 0.2745 | 0.3256 | 51 |
| ADRD | 0.5733 | 0.3258 | 0.4155 | 132 |
| macro average | 0.5375 | 0.4810 | 0.4893 | 412 |
| weighted average | 0.5884 | 0.6068 | 0.5775 | 412 |

### Accuracy per corpus (overall best model, test set)
Corpus is not a model input, but recording conditions differ between corpora and some corpora contain only one class, so this table helps to spot recording-source effects.

| corpus | recordings | accuracy |
| --- | --- | --- |
| wls | 165 | 0.6788 |
| pitt | 110 | 0.5727 |
| ivanova | 79 | 0.5823 |
| vas | 14 | 0.5714 |
| lu | 14 | 0.6429 |
| delaware | 13 | 0.3846 |
| ye | 9 | 0.4444 |
| baycrest | 4 | 0.5000 |
| hopkins | 4 | 0.2500 |

## 9. PCA model-performance experiments
Top two models per feature set by validation Macro-F1, retrained with PCA keeping 90 % and 95 % of the variance (scaler and PCA fitted on the training partition only; frame-level PCA of the acoustic channels for sequence models). Test values are reported for comparison only.

### Original features vs PCA 90%
| feature_set | model | original_inputs | pca_components | val_macro_f1_original | val_macro_f1_PCA 90% | val_macro_f1_change | val_roc_auc_original | val_roc_auc_PCA 90% | test_macro_f1_original | test_macro_f1_PCA 90% | test_roc_auc_original | test_roc_auc_PCA 90% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | SVM | 102 | 43 | 0.5888 | 0.5412 | -0.0476 | 0.7717 | 0.7575 | 0.4893 | 0.4930 | 0.7319 | 0.7210 |
| MFCC+PLP | SVM | 180 | 54 | 0.5743 | 0.5529 | -0.0214 | 0.7611 | 0.7568 | 0.5126 | 0.4724 | 0.7246 | 0.6996 |
| PLP | Stacking | 102 | 44 | 0.5715 | 0.5181 | -0.0534 | 0.7604 | 0.7370 | 0.5499 | 0.5085 | 0.7401 | 0.7098 |
| MFCC+PLP | XGBoost | 180 | 54 | 0.5700 | 0.5634 | -0.0066 | 0.7572 | 0.7330 | 0.5049 | 0.5107 | 0.7426 | 0.6860 |
| MFCC | Stacking | 102 | 43 | 0.5631 | 0.5179 | -0.0453 | 0.7549 | 0.7255 | 0.5468 | 0.4883 | 0.7394 | 0.6990 |
| PLP | CNN-LSTM | 39 | 28 | 0.5610 | 0.4955 | -0.0656 | 0.7279 | 0.7116 | 0.4897 | 0.4919 | 0.6944 | 0.7075 |

### Original features vs PCA 95%
| feature_set | model | original_inputs | pca_components | val_macro_f1_original | val_macro_f1_PCA 95% | val_macro_f1_change | val_roc_auc_original | val_roc_auc_PCA 95% | test_macro_f1_original | test_macro_f1_PCA 95% | test_roc_auc_original | test_roc_auc_PCA 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | SVM | 102 | 56 | 0.5888 | 0.5817 | -0.0071 | 0.7717 | 0.7746 | 0.4893 | 0.4638 | 0.7319 | 0.7252 |
| MFCC+PLP | SVM | 180 | 74 | 0.5743 | 0.5654 | -0.0089 | 0.7611 | 0.7585 | 0.5126 | 0.5231 | 0.7246 | 0.7227 |
| PLP | Stacking | 102 | 56 | 0.5715 | 0.4810 | -0.0905 | 0.7604 | 0.7206 | 0.5499 | 0.5030 | 0.7401 | 0.7049 |
| MFCC+PLP | XGBoost | 180 | 74 | 0.5700 | 0.5522 | -0.0179 | 0.7572 | 0.7346 | 0.5049 | 0.5148 | 0.7426 | 0.6854 |
| MFCC | Stacking | 102 | 56 | 0.5631 | 0.4905 | -0.0726 | 0.7549 | 0.7327 | 0.5468 | 0.4676 | 0.7394 | 0.6969 |
| PLP | CNN-LSTM | 39 | 32 | 0.5610 | 0.5284 | -0.0326 | 0.7279 | 0.7033 | 0.4897 | 0.4929 | 0.6944 | 0.7051 |

## 10. Language ablation (optional experiment)
Language one-hot inputs added to the best classical model of each feature set.

| feature_set | model | language_included | n_features | val_macro_f1 | test_accuracy | test_macro_f1 | test_balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | SVM | False | 102 | 0.5888 | 0.6068 | 0.4893 | 0.4810 |
| MFCC | SVM | True | 105 | 0.5848 | 0.6141 | 0.5057 | 0.4966 |
| PLP | Stacking | False | 102 | 0.5715 | 0.5728 | 0.5499 | 0.5874 |
| PLP | Stacking | True | 105 | 0.5648 | 0.5680 | 0.5592 | 0.6107 |
| MFCC+PLP | SVM | False | 180 | 0.5743 | 0.6141 | 0.5126 | 0.4990 |
| MFCC+PLP | SVM | True | 183 | 0.5903 | 0.6214 | 0.5391 | 0.5237 |

## Comparison and interpretation
- Mean test Macro-F1 over the 9 models: FS-A MFCC = 0.495, FS-B PLP = 0.489, FS-C MFCC+PLP = 0.481. On average, **MFCC** features gave the highest value.
- Mean test Macro-F1 by model family: classical = 0.494, deep (CNN-LSTM, CNN-BiLSTM-Attention) = 0.486, TempoBoostNet = 0.456.
- Mean test recall per class over all configurations: CONTROL = 0.652, MCI = 0.397, ADRD = 0.448. MCI is usually the hardest class because its speech changes are subtler.
- The selected overall model has validation Macro-F1 0.589 and test Macro-F1 0.489 (difference +0.099); a large positive difference would indicate that validation-based selection was optimistic.
- PCA 90%: validation Macro-F1 was higher than with the original features in 0 of 6 selected configurations (mean change -0.040). PCA is not claimed to help unless this number supports it.
- PCA 95%: validation Macro-F1 was higher than with the original features in 0 of 6 selected configurations (mean change -0.038). PCA is not claimed to help unless this number supports it.
- Accuracy is influenced by the class imbalance (CONTROL is the largest class), so Macro-F1, balanced accuracy and ROC-AUC are the more informative metrics for comparing models.
