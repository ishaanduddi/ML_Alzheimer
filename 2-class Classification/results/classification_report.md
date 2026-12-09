# Classification Report - Speech-based Detection of Cognitive Impairment
_Generated automatically on 2026-12-09 10:49 from the notebook results._

> Academic research prototype - not a clinical diagnostic tool.

## 1. Dataset and binary task
### Original diagnosis labels (recordings used)
| original_diagnosis | recordings | diagnostic_group | binary_class |
| --- | --- | --- | --- |
| Control | 1140 | CONTROL | CONTROL |
| ProbableAD | 441 | ADRD | Cognitive Impairment |
| MCI | 268 | MCI | Cognitive Impairment |
| AD | 170 | ADRD | Cognitive Impairment |
| PPA | 39 | ADRD | Cognitive Impairment |

### Binary class definition
- Class 0: **CONTROL**; class 1 (positive class): **Cognitive Impairment (MCI + ADRD)** = MCI + ProbableAD + AD + PPA. The positive class is not called AD/ADRD because it also contains MCI.

| class_id | class | recordings | percent |
| --- | --- | --- | --- |
| 0 | CONTROL | 1140 | 55.4 |
| 1 | Cognitive Impairment | 918 | 44.6 |

### Train / validation / test split
The official test set is kept as the held-out test set; a validation subset (about 15 %) is taken from the official training set, stratified by diagnostic sub-group (CONTROL / MCI / ADRD, which also stratifies the binary label) and grouped by UID (random_state = 42). The partitions are the same as in the earlier three-class version. Each UID appears in exactly one partition.

| partition | recordings | CONTROL | Cognitive Impairment |
| --- | --- | --- | --- |
| train | 1411 | 776 (55.0%) | 635 (45.0%) |
| val | 235 | 135 (57.4%) | 100 (42.6%) |
| test | 412 | 229 (55.6%) | 183 (44.4%) |
| total | 2058 | 1140 (55.4%) | 918 (44.6%) |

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
| CNN-LSTM, CNN-BiLSTM-Attention | class-weighted binary cross-entropy (compute_class_weight) |
| TempoBoostNet | BiLSTM stage: the same class-weighted loss; XGBoost stage: balanced `sample_weight` |

No oversampling or synthetic data is used, and the validation and test sets keep their natural distribution.

## 4. TempoBoostNet
- **From the reference paper** (Kuppusamy & Rajesh, Egyptian Informatics Journal 34 (2026) 100978, Sections 3.3.5, 3.4, Table 3): standardised frame-level features (25 ms / 10 ms) -> 2-layer BiLSTM (128 units per direction) -> hidden states **summed over time** (256-d) -> XGBoost (500 trees, depth 6, subsample 0.8, learning rate 0.05); dropout 0.6, L2 kernel regularisation 0.02, Dense(32, swish), Adam (0.001), gradient clipping 1.0, batch 32, 100 epochs.
- **Project adaptations**: input = 39 / 39 / 78 MFCC / PLP channels (no chroma, spectral contrast, log-Mel or Wav2Vec 2.0); the 24 auxiliary features pass through a small dense branch (16 swish units) and are fused with the temporal representation; the BiLSTM is first trained with a temporary head (Dense(32, swish) + auxiliary branch -> one logit, class-weighted loss); the output layer is then removed and XGBoost is fitted on the TRAINING representations (256-d sum + 16-d auxiliary); recurrent dropout 0.3 is applied as inter-layer dropout because cuDNN LSTMs do not support recurrent dropout (not equivalent); best epoch by validation Macro-F1 with early stopping. This is an adaptation, not an exact reproduction of the paper.

## 5. All 27 configurations (validation Macro-F1 for selection, test metrics reported)
Precision, recall and F1 refer to the positive class (Cognitive Impairment); ROC-AUC uses the positive-class probability. `n_features` = classical-model inputs, or frame channels for the sequence models (which also receive `n_auxiliary` = 24 auxiliary features). Classical models had a small hyperparameter search on the validation set and the networks used validation-based epoch selection, so validation scores are slightly optimistic; the untouched test set gives the unbiased estimate.

| feature_set | model | n_features | n_auxiliary | val_macro_f1 | test_accuracy | test_precision | test_recall | test_f1 | test_macro_f1 | test_roc_auc | test_balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | XGBoost | 102 | 24 | 0.6889 | 0.6189 | 0.5714 | 0.5683 | 0.5699 | 0.6139 | 0.6580 | 0.6138 |
| MFCC | SVM | 102 | 24 | 0.6900 | 0.6481 | 0.6301 | 0.5027 | 0.5593 | 0.6332 | 0.6851 | 0.6335 |
| MFCC | Random Forest | 102 | 24 | 0.6781 | 0.6359 | 0.6051 | 0.5191 | 0.5588 | 0.6245 | 0.6809 | 0.6242 |
| MFCC | Logistic Regression | 102 | 24 | 0.6452 | 0.6238 | 0.5737 | 0.5956 | 0.5845 | 0.6204 | 0.6705 | 0.6210 |
| MFCC | Decision Tree | 102 | 24 | 0.6132 | 0.5558 | 0.5000 | 0.5246 | 0.5120 | 0.5522 | 0.5532 | 0.5527 |
| MFCC | Stacking | 102 | 24 | 0.6785 | 0.6311 | 0.5847 | 0.5847 | 0.5847 | 0.6264 | 0.6942 | 0.6264 |
| MFCC | CNN-LSTM | 39 | 24 | 0.6918 | 0.6117 | 0.5762 | 0.4754 | 0.5210 | 0.5972 | 0.6496 | 0.5980 |
| MFCC | CNN-BiLSTM-Attention | 39 | 24 | 0.6509 | 0.5655 | 0.5087 | 0.6393 | 0.5666 | 0.5655 | 0.6346 | 0.5729 |
| MFCC | TempoBoostNet | 39 | 24 | 0.5837 | 0.5898 | 0.5393 | 0.5246 | 0.5319 | 0.5834 | 0.6168 | 0.5833 |
| PLP | XGBoost | 102 | 24 | 0.6889 | 0.6723 | 0.6348 | 0.6175 | 0.6260 | 0.6672 | 0.6958 | 0.6668 |
| PLP | SVM | 102 | 24 | 0.7025 | 0.6529 | 0.6316 | 0.5246 | 0.5731 | 0.6404 | 0.6908 | 0.6400 |
| PLP | Random Forest | 102 | 24 | 0.6527 | 0.6626 | 0.6528 | 0.5137 | 0.5749 | 0.6476 | 0.6875 | 0.6477 |
| PLP | Logistic Regression | 102 | 24 | 0.6206 | 0.6383 | 0.5934 | 0.5902 | 0.5918 | 0.6336 | 0.6637 | 0.6335 |
| PLP | Decision Tree | 102 | 24 | 0.6212 | 0.6214 | 0.5628 | 0.6612 | 0.6080 | 0.6209 | 0.6422 | 0.6254 |
| PLP | Stacking | 102 | 24 | 0.6712 | 0.6602 | 0.6150 | 0.6284 | 0.6216 | 0.6566 | 0.7064 | 0.6570 |
| PLP | CNN-LSTM | 39 | 24 | 0.6889 | 0.6626 | 0.6375 | 0.5574 | 0.5948 | 0.6529 | 0.6904 | 0.6521 |
| PLP | CNN-BiLSTM-Attention | 39 | 24 | 0.6257 | 0.5874 | 0.5399 | 0.4809 | 0.5087 | 0.5765 | 0.6123 | 0.5767 |
| PLP | TempoBoostNet | 39 | 24 | 0.5669 | 0.6578 | 0.6280 | 0.5628 | 0.5937 | 0.6490 | 0.6675 | 0.6482 |
| MFCC+PLP | XGBoost | 180 | 24 | 0.6961 | 0.6505 | 0.6168 | 0.5628 | 0.5886 | 0.6424 | 0.6777 | 0.6417 |
| MFCC+PLP | SVM | 180 | 24 | 0.6797 | 0.6335 | 0.6067 | 0.4973 | 0.5465 | 0.6195 | 0.6828 | 0.6198 |
| MFCC+PLP | Random Forest | 180 | 24 | 0.6566 | 0.6626 | 0.6410 | 0.5464 | 0.5900 | 0.6517 | 0.6875 | 0.6510 |
| MFCC+PLP | Logistic Regression | 180 | 24 | 0.6219 | 0.6214 | 0.5714 | 0.5902 | 0.5806 | 0.6178 | 0.6728 | 0.6182 |
| MFCC+PLP | Decision Tree | 180 | 24 | 0.6054 | 0.5364 | 0.4780 | 0.4754 | 0.4767 | 0.5303 | 0.5376 | 0.5303 |
| MFCC+PLP | Stacking | 180 | 24 | 0.7009 | 0.6481 | 0.5990 | 0.6284 | 0.6133 | 0.6452 | 0.6964 | 0.6461 |
| MFCC+PLP | CNN-LSTM | 78 | 24 | 0.6552 | 0.6214 | 0.6552 | 0.3115 | 0.4222 | 0.5703 | 0.6689 | 0.5902 |
| MFCC+PLP | CNN-BiLSTM-Attention | 78 | 24 | 0.6413 | 0.6335 | 0.6176 | 0.4590 | 0.5266 | 0.6138 | 0.6608 | 0.6160 |
| MFCC+PLP | TempoBoostNet | 78 | 24 | 0.6226 | 0.6214 | 0.5789 | 0.5410 | 0.5593 | 0.6137 | 0.6651 | 0.6133 |

### Hyperparameters selected on the validation set
| feature_set | model | selected_params |
| --- | --- | --- |
| MFCC | XGBoost | {"max_depth": 4, "n_estimators": 169} |
| MFCC | SVM | {"C": 5.0} |
| MFCC | Random Forest | {"max_depth": null, "min_samples_leaf": 3} |
| MFCC | Logistic Regression | {"C": 0.01} |
| MFCC | Decision Tree | {"max_depth": 8, "min_samples_leaf": 5} |
| MFCC | Stacking | {} |
| MFCC | CNN-LSTM | {} |
| MFCC | CNN-BiLSTM-Attention | {} |
| MFCC | TempoBoostNet | {"architecture": {"hidden_units": 128, "n_layers": 2, "dropout": 0.6, "inter_layer_dropout": 0.3, "l2_kernel": 0.02, "dense_units": 32, "auxiliary_units": 16, "xgboost_representation": "sum", "xgboost_auxiliary": "dense"}, "xgboost": {"n_estimators": 500, "max_depth": 6, "subsample": 0.8, "learning_rate": 0.05, "objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "random_state": 42, "n_jobs": -1}, "best_epoch": 9} |
| PLP | XGBoost | {"max_depth": 4, "n_estimators": 205} |
| PLP | SVM | {"C": 2.0} |
| PLP | Random Forest | {"max_depth": null, "min_samples_leaf": 3} |
| PLP | Logistic Regression | {"C": 0.01} |
| PLP | Decision Tree | {"max_depth": 4, "min_samples_leaf": 10} |
| PLP | Stacking | {} |
| PLP | CNN-LSTM | {} |
| PLP | CNN-BiLSTM-Attention | {} |
| PLP | TempoBoostNet | {"architecture": {"hidden_units": 128, "n_layers": 2, "dropout": 0.6, "inter_layer_dropout": 0.3, "l2_kernel": 0.02, "dense_units": 32, "auxiliary_units": 16, "xgboost_representation": "sum", "xgboost_auxiliary": "dense"}, "xgboost": {"n_estimators": 500, "max_depth": 6, "subsample": 0.8, "learning_rate": 0.05, "objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "random_state": 42, "n_jobs": -1}, "best_epoch": 8} |
| MFCC+PLP | XGBoost | {"max_depth": 6, "n_estimators": 224} |
| MFCC+PLP | SVM | {"C": 5.0} |
| MFCC+PLP | Random Forest | {"max_depth": null, "min_samples_leaf": 3} |
| MFCC+PLP | Logistic Regression | {"C": 0.1} |
| MFCC+PLP | Decision Tree | {"max_depth": 10, "min_samples_leaf": 5} |
| MFCC+PLP | Stacking | {} |
| MFCC+PLP | CNN-LSTM | {} |
| MFCC+PLP | CNN-BiLSTM-Attention | {} |
| MFCC+PLP | TempoBoostNet | {"architecture": {"hidden_units": 128, "n_layers": 2, "dropout": 0.6, "inter_layer_dropout": 0.3, "l2_kernel": 0.02, "dense_units": 32, "auxiliary_units": 16, "xgboost_representation": "sum", "xgboost_auxiliary": "dense"}, "xgboost": {"n_estimators": 500, "max_depth": 6, "subsample": 0.8, "learning_rate": 0.05, "objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "random_state": 42, "n_jobs": -1}, "best_epoch": 23} |

## 6. Per-class precision, recall and F1 (test set)
| feature_set | model | test_CONTROL_precision | test_CONTROL_recall | test_CONTROL_f1 | test_COGNITIVE_IMPAIRMENT_precision | test_COGNITIVE_IMPAIRMENT_recall | test_COGNITIVE_IMPAIRMENT_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | XGBoost | 0.6565 | 0.6594 | 0.6580 | 0.5714 | 0.5683 | 0.5699 |
| MFCC | SVM | 0.6579 | 0.7642 | 0.7071 | 0.6301 | 0.5027 | 0.5593 |
| MFCC | Random Forest | 0.6549 | 0.7293 | 0.6901 | 0.6051 | 0.5191 | 0.5588 |
| MFCC | Logistic Regression | 0.6667 | 0.6463 | 0.6563 | 0.5737 | 0.5956 | 0.5845 |
| MFCC | Decision Tree | 0.6045 | 0.5808 | 0.5924 | 0.5000 | 0.5246 | 0.5120 |
| MFCC | Stacking | 0.6681 | 0.6681 | 0.6681 | 0.5847 | 0.5847 | 0.5847 |
| MFCC | CNN-LSTM | 0.6322 | 0.7205 | 0.6735 | 0.5762 | 0.4754 | 0.5210 |
| MFCC | CNN-BiLSTM-Attention | 0.6374 | 0.5066 | 0.5645 | 0.5087 | 0.6393 | 0.5666 |
| MFCC | TempoBoostNet | 0.6282 | 0.6419 | 0.6350 | 0.5393 | 0.5246 | 0.5319 |
| PLP | XGBoost | 0.7009 | 0.7162 | 0.7084 | 0.6348 | 0.6175 | 0.6260 |
| PLP | SVM | 0.6654 | 0.7555 | 0.7076 | 0.6316 | 0.5246 | 0.5731 |
| PLP | Random Forest | 0.6679 | 0.7817 | 0.7203 | 0.6528 | 0.5137 | 0.5749 |
| PLP | Logistic Regression | 0.6739 | 0.6769 | 0.6754 | 0.5934 | 0.5902 | 0.5918 |
| PLP | Decision Tree | 0.6853 | 0.5895 | 0.6338 | 0.5628 | 0.6612 | 0.6080 |
| PLP | Stacking | 0.6978 | 0.6856 | 0.6916 | 0.6150 | 0.6284 | 0.6216 |
| PLP | CNN-LSTM | 0.6786 | 0.7467 | 0.7110 | 0.6375 | 0.5574 | 0.5948 |
| PLP | CNN-BiLSTM-Attention | 0.6185 | 0.6725 | 0.6444 | 0.5399 | 0.4809 | 0.5087 |
| PLP | TempoBoostNet | 0.6774 | 0.7336 | 0.7044 | 0.6280 | 0.5628 | 0.5937 |
| MFCC+PLP | XGBoost | 0.6735 | 0.7205 | 0.6962 | 0.6168 | 0.5628 | 0.5886 |
| MFCC+PLP | SVM | 0.6489 | 0.7424 | 0.6925 | 0.6067 | 0.4973 | 0.5465 |
| MFCC+PLP | Random Forest | 0.6758 | 0.7555 | 0.7134 | 0.6410 | 0.5464 | 0.5900 |
| MFCC+PLP | Logistic Regression | 0.6637 | 0.6463 | 0.6549 | 0.5714 | 0.5902 | 0.5806 |
| MFCC+PLP | Decision Tree | 0.5826 | 0.5852 | 0.5839 | 0.4780 | 0.4754 | 0.4767 |
| MFCC+PLP | Stacking | 0.6909 | 0.6638 | 0.6771 | 0.5990 | 0.6284 | 0.6133 |
| MFCC+PLP | CNN-LSTM | 0.6123 | 0.8690 | 0.7184 | 0.6552 | 0.3115 | 0.4222 |
| MFCC+PLP | CNN-BiLSTM-Attention | 0.6413 | 0.7729 | 0.7010 | 0.6176 | 0.4590 | 0.5266 |
| MFCC+PLP | TempoBoostNet | 0.6515 | 0.6856 | 0.6681 | 0.5789 | 0.5410 | 0.5593 |

## 7. Best model per feature set (selected by validation Macro-F1)
| feature_set | model | n_features | n_auxiliary | val_macro_f1 | test_accuracy | test_precision | test_recall | test_f1 | test_macro_f1 | test_roc_auc | test_balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PLP | SVM | 102 | 24 | 0.7025 | 0.6529 | 0.6316 | 0.5246 | 0.5731 | 0.6404 | 0.6908 | 0.6400 |
| MFCC+PLP | Stacking | 180 | 24 | 0.7009 | 0.6481 | 0.5990 | 0.6284 | 0.6133 | 0.6452 | 0.6964 | 0.6461 |
| MFCC | CNN-LSTM | 39 | 24 | 0.6918 | 0.6117 | 0.5762 | 0.4754 | 0.5210 | 0.5972 | 0.6496 | 0.5980 |

## 8. Overall best model (selected by validation Macro-F1)
**PLP + SVM** (validation Macro-F1 0.7025). Test results: accuracy 0.6529, precision 0.6316, recall 0.5246, F1 0.5731, Macro-F1 0.6404, ROC-AUC 0.6908, balanced accuracy 0.6400.

Confusion matrix (test set):

|  | predicted CONTROL | predicted Cognitive Impairment |
| --- | --- | --- |
| true CONTROL | 173 | 56 |
| true Cognitive Impairment | 87 | 96 |

Classification report (test set):

| class | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| CONTROL | 0.6654 | 0.7555 | 0.7076 | 229 |
| Cognitive Impairment | 0.6316 | 0.5246 | 0.5731 | 183 |
| macro average | 0.6485 | 0.6400 | 0.6404 | 412 |

Share predicted as Cognitive Impairment per diagnostic sub-group (descriptive, test set):

| group | recordings | predicted_cognitive_impairment |
| --- | --- | --- |
| CONTROL | 229 | 0.2445 |
| MCI | 51 | 0.6078 |
| ADRD | 132 | 0.4924 |

### Accuracy per corpus (overall best model, test set)
Corpus is not a model input, but recording conditions differ between corpora and some corpora contain only one class, so this table helps to spot recording-source effects.

| corpus | recordings | accuracy |
| --- | --- | --- |
| wls | 165 | 0.6424 |
| pitt | 110 | 0.6818 |
| ivanova | 79 | 0.7215 |
| vas | 14 | 0.4286 |
| lu | 14 | 0.5000 |
| delaware | 13 | 0.5385 |
| ye | 9 | 0.7778 |
| baycrest | 4 | 0.7500 |
| hopkins | 4 | 0.2500 |

## 9. PCA model-performance experiments
Top two models per feature set by validation Macro-F1, retrained with PCA keeping 90 % and 95 % of the variance (scaler and PCA fitted on the training partition only; frame-level PCA of the acoustic channels for sequence models). Test values are reported for comparison only.

### Original features vs PCA 90%
| feature_set | model | original_inputs | pca_components | val_macro_f1_original | val_macro_f1_PCA 90% | val_macro_f1_change | val_roc_auc_original | val_roc_auc_PCA 90% | test_macro_f1_original | test_macro_f1_PCA 90% | test_roc_auc_original | test_roc_auc_PCA 90% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PLP | SVM | 102 | 44 | 0.7025 | 0.7045 | 0.0021 | 0.7443 | 0.7527 | 0.6404 | 0.6177 | 0.6908 | 0.6588 |
| MFCC+PLP | Stacking | 180 | 54 | 0.7009 | 0.6379 | -0.0630 | 0.7359 | 0.7304 | 0.6452 | 0.6170 | 0.6964 | 0.6671 |
| MFCC+PLP | XGBoost | 180 | 54 | 0.6961 | 0.6704 | -0.0257 | 0.7376 | 0.7240 | 0.6424 | 0.6054 | 0.6777 | 0.6341 |
| MFCC | CNN-LSTM | 39 | 29 | 0.6918 | 0.6631 | -0.0287 | 0.7257 | 0.6939 | 0.5972 | 0.6122 | 0.6496 | 0.6821 |
| MFCC | SVM | 102 | 43 | 0.6900 | 0.6862 | -0.0039 | 0.7402 | 0.7347 | 0.6332 | 0.6283 | 0.6851 | 0.6777 |
| PLP | XGBoost | 102 | 44 | 0.6889 | 0.6315 | -0.0574 | 0.7379 | 0.6899 | 0.6672 | 0.6049 | 0.6958 | 0.6437 |

### Original features vs PCA 95%
| feature_set | model | original_inputs | pca_components | val_macro_f1_original | val_macro_f1_PCA 95% | val_macro_f1_change | val_roc_auc_original | val_roc_auc_PCA 95% | test_macro_f1_original | test_macro_f1_PCA 95% | test_roc_auc_original | test_roc_auc_PCA 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PLP | SVM | 102 | 56 | 0.7025 | 0.6951 | -0.0073 | 0.7443 | 0.7479 | 0.6404 | 0.6068 | 0.6908 | 0.6534 |
| MFCC+PLP | Stacking | 180 | 74 | 0.7009 | 0.6544 | -0.0465 | 0.7359 | 0.7307 | 0.6452 | 0.6279 | 0.6964 | 0.6767 |
| MFCC+PLP | XGBoost | 180 | 74 | 0.6961 | 0.6769 | -0.0192 | 0.7376 | 0.7259 | 0.6424 | 0.6137 | 0.6777 | 0.6490 |
| MFCC | CNN-LSTM | 39 | 33 | 0.6918 | 0.6709 | -0.0209 | 0.7257 | 0.6935 | 0.5972 | 0.6256 | 0.6496 | 0.6816 |
| MFCC | SVM | 102 | 56 | 0.6900 | 0.7053 | 0.0153 | 0.7402 | 0.7460 | 0.6332 | 0.6313 | 0.6851 | 0.6875 |
| PLP | XGBoost | 102 | 56 | 0.6889 | 0.6145 | -0.0744 | 0.7379 | 0.6816 | 0.6672 | 0.6027 | 0.6958 | 0.6360 |

## 10. Language ablation (optional experiment)
Language one-hot inputs added to the best classical model of each feature set.

| feature_set | model | language_included | n_features | val_macro_f1 | test_accuracy | test_macro_f1 | test_balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MFCC | SVM | False | 102 | 0.6900 | 0.6481 | 0.6332 | 0.6335 |
| MFCC | SVM | True | 105 | 0.6996 | 0.6748 | 0.6613 | 0.6608 |
| PLP | SVM | False | 102 | 0.7025 | 0.6529 | 0.6404 | 0.6400 |
| PLP | SVM | True | 105 | 0.7182 | 0.6602 | 0.6482 | 0.6477 |
| MFCC+PLP | Stacking | False | 180 | 0.7009 | 0.6481 | 0.6452 | 0.6461 |
| MFCC+PLP | Stacking | True | 183 | 0.7128 | 0.6602 | 0.6581 | 0.6597 |

## Comparison and interpretation
- Mean test Macro-F1 over the 9 models: FS-A MFCC = 0.602, FS-B PLP = 0.638, FS-C MFCC+PLP = 0.612. On average, **PLP** features gave the highest value.
- Mean test Macro-F1 by model family: classical = 0.625, deep (CNN-LSTM, CNN-BiLSTM-Attention) = 0.596, TempoBoostNet = 0.615.
- Mean test recall (sensitivity) for Cognitive Impairment = 0.544; mean specificity (CONTROL recall) = 0.693.
- The selected overall model has validation Macro-F1 0.702 and test Macro-F1 0.640 (difference +0.062); a large positive difference would indicate that validation-based selection was optimistic.
- PCA 90%: validation Macro-F1 was higher than with the original features in 1 of 6 selected configurations (mean change -0.029). PCA is not claimed to help unless this number supports it.
- PCA 95%: validation Macro-F1 was higher than with the original features in 1 of 6 selected configurations (mean change -0.026). PCA is not claimed to help unless this number supports it.
- Accuracy is influenced by the class imbalance (CONTROL is the majority class), so Macro-F1, balanced accuracy and ROC-AUC are the more informative metrics for comparing models.
