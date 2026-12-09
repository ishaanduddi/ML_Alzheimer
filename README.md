# Alzheimer's Disease Detection Using Spontaneous Speech
### Acoustic Feature Extraction, Machine Learning Classification and Explainability

B.Tech CSE academic machine learning project.

> **Academic research prototype — not a clinical diagnostic tool.**
> No results are reported in this README. All numbers (metrics, tables and figures) are produced when
> `main.ipynb` is run and are saved in `results/`.

---

## 1. Project overview
Alzheimer's disease and related dementias change the way people speak. Pauses get longer and more frequent,
speech slows down, prosody becomes flatter and voice quality changes. This project studies whether these changes
can be detected automatically from **acoustic** properties of spontaneous speech recordings. No transcripts are used.

The project builds a complete pipeline: audio preprocessing → feature extraction (MFCC, PLP, prosodic and voice
quality features) → 7 classifiers × 3 feature sets (21 configurations) → evaluation → PCA/LDA and correlation
analysis → PCA dimensionality study → SHAP/LIME explanations → a Streamlit demo.

## 2. Problem statement
Given a short spontaneous-speech recording, classify the speaker into one of **three** classes:
**CONTROL** (healthy), **MCI** (mild cognitive impairment) or **ADRD** (Alzheimer's disease and related dementias).

## 3. Objectives
1. Build a reproducible, leakage-safe preprocessing and feature-extraction pipeline for MP3 speech recordings.
2. Compare MFCC, PLP and MFCC+PLP representations (each combined with prosodic and voice-quality features).
3. Compare classical ML (XGBoost, SVM, Random Forest, Stacking), deep sequence models (CNN-LSTM,
   CNN-BiLSTM-Attention) and a hybrid model (TempoBoostNet, BiLSTM + XGBoost).
4. Analyse class separability (PCA, LDA), feature redundancy (correlation) and the effect of PCA dimensionality reduction.
5. Explain the predictions with SHAP and LIME.
6. Demonstrate the pipeline in a simple Streamlit application.

## 4. Dataset (from inspecting the supplied folder)
Folder: `2_alzheimer_s_Dementia/` (provided by the faculty; never modified by the code).

| Item | Content |
|---|---|
| `metadata.csv` | 2,058 rows. Columns: `uid, age, gender, split, hash, filesize_kb, diagnosis, race, language, handedness, education, corpus` |
| `train_labels.csv` | 1,646 rows. `uid, diagnosis_control, diagnosis_mci, diagnosis_adrd` (one-hot, already 3 classes) |
| `test_labels.csv` | 412 rows, same columns |
| `train_audios/` | 1,646 MP3 files named `<uid>.mp3` |
| `test_audios/` | 412 MP3 files named `<uid>.mp3` |
| `train_audios_sample/` | 15 MP3 files, copies of training files (not used) |

What the inspection found:
- 2,058 recordings with **2,058 unique UIDs**: one recording per UID, no duplicate UIDs and no duplicate file hashes.
  Every UID has its audio file, and no audio file is missing from the metadata.
- **There is no participant/speaker identifier.** It therefore **cannot be verified** that the 2,058 recordings come
  from 2,058 different people (some source corpora, such as Pitt, contain repeated visits of the same person). UID is
  used as the grouping unit for splitting. This is a limitation of the dataset.
- Audio: MP3, 48 kHz, mono, 128 kbit/s. Most recordings are about 16 s long (the longest is about 23 s, estimated from file sizes).
- Missing values: `race` (1,906), `handedness` (1,929), `education` (723). `age`, `gender`, `language` and `corpus` are complete.
- Languages: English 1,655, Spanish 360, Mandarin 43. Corpora: wls, pitt, ivanova, vas, delaware, lu, ye, hopkins, baycrest, depaul.
- Several corpora contain only one or two classes (e.g. `hopkins` is all PPA, `ye` is all MCI). Corpus is therefore
  strongly related to the label and is **not** used as an input.
- The official split has train 1,646 and test 412 recordings with nearly identical class proportions, so it is kept.

## 5. Original diagnosis labels
| Original label (as spelled in `metadata.csv`) | Recordings |
|---|---|
| Control | 1,140 |
| ProbableAD | 441 |
| MCI | 268 |
| AD | 170 |
| PPA | 39 |

## 6. Final three-class mapping
| Original diagnosis | Final class |
|---|---|
| Control | **CONTROL** (1,140) |
| MCI | **MCI** (268) |
| ProbableAD | **ADRD** |
| AD | **ADRD** |
| PPA | **ADRD** (441 + 170 + 39 = 650) |

**ADRD (Alzheimer's disease and related dementias) combines ProbableAD, AD and PPA (primary progressive aphasia).**
This is a fixed project decision: the task is a three-class problem, not a five-class one.

The mapping is defined once in `src/utils.py` (`DIAGNOSIS_MAPPING`). Labels are normalised first (upper case, spaces,
underscores and hyphens removed), so "Control" and "CONTROL" are treated the same. Unknown labels are printed and
excluded, never silently assigned to a class. The original label is kept in `original_diagnosis` and the new label
in `final_diagnosis`. The mapping agrees with the supplied one-hot label files for every UID, and the code checks
this automatically.

**Data splitting.** The official test set (412) is the held-out test set. About 15 % of the official training set
becomes the validation set (stratified by final class, grouped by UID, `random_state = 42`). The test set is used only
for the final evaluation and never for training, feature selection, PCA fitting or model selection.

**Inputs that are never used as features:** uid, hash, race, handedness, corpus, filesize, split, original diagnosis,
final diagnosis and education. Age and gender are the only demographic inputs. Language is tested only in a
separate, optional ablation.

## 7. Audio preprocessing (`src/audio_preprocessing.py`)
1. Load the MP3, convert it to mono and resample it to 16 kHz.
2. RMS loudness normalisation to −20 dBFS (no clipping).
3. 80 Hz high-pass Butterworth filter (4th order, zero-phase) to remove rumble and hum.
4. **Wiener noise reduction** (reference paper, Eq. 1): H(f) = Sxx / (Sxx + Snn). The noise spectrum is estimated
   from the quietest 10 % of frames. A gain floor of 0.1 limits the attenuation to 20 dB, and the step is skipped if a
   recording is already clean (estimated SNR > 30 dB), so useful speech is not damaged.
5. **Mahalanobis-distance speech/silence detection** (reference paper, Section 3.2.2): noise mean and standard deviation
   are taken from a 200 ms background window (the quietest 200 ms block). Each sample's distance |x − μ|/σ is compared
   with a threshold of 3, and each 10 ms window is labelled speech or silence by majority vote. Gaps shorter than
   250 ms count as speech.

**Pauses are not cut out.** The cleaned waveform keeps the original length and only mutes silent regions, so pause
timing is preserved. This matters because pause behaviour is one of the most important prosodic markers of
cognitive decline. Every step can be switched on or off in `PREPROCESSING_CONFIG`. The original MP3 files are
never overwritten. For 2–3 selected recordings a figure shows (a) the original waveform, (b) the normalised, filtered
and denoised waveform, (c) the final cleaned speech, (d) the original spectrogram and (e) the cleaned spectrogram.

## 8. MFCC features
librosa, 16 kHz, 13 coefficients, FFT 512, 400-sample (25 ms) Hann window, 160-sample (10 ms) hop and 40 Mel bands.
The mean and standard deviation of each coefficient over the speech frames give **26 utterance-level features**.
The frame-level MFCC matrix is kept for the deep models.

## 9. PLP features
Perceptual Linear Prediction (Hermansky, 1990). It is implemented with NumPy in `feature_extraction.py`, so no extra
library is needed and MFCC is never used as a substitute. Steps: power spectrum (same framing as MFCC) →
critical-band filters on the Bark scale → equal-loudness pre-emphasis → cube-root intensity–loudness compression →
inverse DFT (autocorrelation) → LPC of order 12 (Levinson–Durbin) → 13 cepstral coefficients. The mean and standard
deviation of each coefficient give **26 features**. Frame-level PLP sequences are kept for the deep models.

## 10. Prosodic and voice-quality features
**Prosodic (17):** pitch mean, std, minimum and maximum (Praat); energy mean and std (dB, speech frames); pause count,
total, mean, std and maximum duration; pause rate per minute; speech duration; total duration; speech-to-pause ratio;
speaking rate; articulation rate.
- *Speaking rate* = estimated syllables / **total** recording duration (pauses included).
- *Articulation rate* = estimated syllables / **speech** duration (pauses excluded).
- Syllables are counted as prominent, voiced peaks of the energy contour (a simplified version of de Jong & Wempe, 2009).

**Voice quality (5):** jitter (local, RAP), shimmer (local, APQ3) and HNR, measured with Praat through Parselmouth.
Recordings with too little voicing produce NaN values. These are imputed with **training-set medians** before any
classifier sees them, and infinities are converted to NaN first.

## 11. The three feature configurations
| Set | Classical models (fixed-length vector) | Deep models (frame sequence) |
|---|---|---|
| A. MFCC | 26 MFCC + 17 prosodic + 5 voice quality + age + gender = 50 | 13 MFCC per frame |
| B. PLP | 26 PLP + 17 + 5 + 2 = 50 | 13 PLP per frame |
| C. MFCC + PLP | 26 + 26 + 17 + 5 + 2 = 76 | 26 per frame (MFCC and PLP concatenated) |

Features are cached in `features/` as three CSV files (`features_mfcc.csv`, `features_plp.csv`,
`features_mfcc_plp.csv`) and two compressed NPZ files of sequences (the MFCC+PLP sequence is formed when it is loaded).

## 12. The seven classification models (`src/models.py`)
Every model outputs exactly three classes: 0 = CONTROL, 1 = MCI, 2 = ADRD.

| Model | Key settings |
|---|---|
| **XGBoost** | 300 trees (early stopping on validation), depth 4, lr 0.03, subsample 0.8, colsample 0.8, `multi:softprob`, balanced sample weights |
| **SVM** | RBF, C = 1, gamma = scale, class_weight = balanced, probability = True, StandardScaler |
| **Random Forest** | 400 trees, depth 12, min_samples_split 5, min_samples_leaf 2, class_weight = balanced_subsample |
| **CNN-LSTM** | Conv1D(64, k=3) + ReLU + MaxPool → LSTM(64) → Dropout 0.3 → Dense(64) → 3-class softmax |
| **CNN-BiLSTM-Attention** | Conv1D(64) + MaxPool → BiLSTM(64 per direction) → trainable additive attention → Dropout 0.4 → Dense(64) → softmax |
| **TempoBoostNet (adapted)** | 2-layer BiLSTM (128 per direction) → hidden states summed over time (256-d) → XGBoost (500 trees, depth 6, lr 0.05, subsample 0.8) |
| **Stacking** | XGBoost + SVM + Random Forest + Logistic Regression → Logistic Regression meta-classifier trained on **5-fold out-of-fold** probabilities |

Deep-model training: Adam (lr 0.001, weight decay 1e-4), batch size 16, up to 50 epochs, early stopping (patience 8)
on **validation Macro-F1**, class-weighted cross-entropy and automatic GPU/CPU selection.

**About TempoBoostNet.** It follows the reference paper (*Kuppusamy & Rajesh, "Alzheimer's detection using audio
through deep learning techniques", Egyptian Informatics Journal 34 (2026) 100978*, supplied as
`Sir - paper reference.pdf`). From the paper it keeps: a 2-layer BiLSTM with 128 units, dropout 0.6, L2 kernel
regularisation 0.02, Dense(32, swish), Adam with lr 0.001, gradient clipping at 1.0, batch size 32 and up to 100
epochs, with the time-summed 256-d BiLSTM representation classified by XGBoost instead of softmax. It is an
**adapted implementation, not an exact reproduction**:
- the inputs are this project's MFCC/PLP sequences (the paper also used chroma, spectral contrast, log-Mel, frame-level
  F0/jitter/shimmer and Wav2Vec2 embeddings; Wav2Vec2 is excluded by the project rules);
- there are three classes instead of two;
- PyTorch's LSTM has no recurrent dropout, so dropout 0.3 between the layers is used instead;
- the paper does not say how the BiLSTM is trained before XGBoost, so here it is trained with a temporary softmax head
  (on the mean-pooled states, for numerical stability) and then frozen.

## 13. The 21 configurations
3 feature sets × 7 models = 21 configurations. All of them use the **same** train/validation/test partitions and the
same seed (42). Every model is selected by validation Macro-F1, and test results are reported only for comparison.

## 14. PCA and LDA (`src/feature_analysis.py`)
Only PCA and LDA are used for class separability (no t-SNE, UMAP or K-Means). Features are standardised, and the
scaler, PCA and LDA are **fitted on the training data only**. Validation samples are projected with the fitted
transforms. Outputs: 2-D PCA and LDA scatter plots for the three feature sets (training and validation rows), a
cumulative explained-variance plot and LDA validation scores as a numeric measure of separability.

## 15. Correlation analysis
Pearson correlation heatmaps for the MFCC statistics, the PLP statistics and all acoustic features combined, computed
on training data. Pairs with |r| ≥ 0.9 are listed to show redundancy.

## 16. Dimensionality reduction
The top two models of each feature set (by validation Macro-F1, six configurations in total) are retrained with PCA
keeping 90 %, 95 % and 99 % of the variance. For sequence models the PCA is applied frame by frame. The study compares
the number of inputs, accuracy, Macro-F1 and training time. PCA is not assumed to help; the results decide.

## 17. Evaluation metrics (`src/evaluation.py`)
Accuracy, macro precision, macro recall, weighted F1, **Macro-F1**, **one-vs-rest macro ROC-AUC** and **balanced
accuracy**, plus per-class precision, recall and F1 for CONTROL, MCI and ADRD. Because the classes are imbalanced
(CONTROL ≈ 55 %), Macro-F1 and balanced accuracy matter more than accuracy. Figures: a model comparison bar chart,
all 21 confusion matrices in one figure, ROC curves for the best model of each feature set, and training/validation
loss curves. Reports: `results/classification_report.md` and `results/model_results.csv`. A per-corpus accuracy table
checks for recording-source effects.

## 18. SHAP and LIME (`src/explainability.py`)
The best **classical** model (by validation Macro-F1) is explained. SHAP and LIME need named, fixed-length features,
which the frame-level sequence models do not have.
- **SHAP:** TreeExplainer for XGBoost and Random Forest; a model-agnostic Permutation explainer for SVM and Stacking.
  Multiclass output is handled per class. Outputs: a feature-importance bar plot (stacked by class), a summary
  (beeswarm) plot for each class and a waterfall plot for each selected sample.
- **LIME:** LimeTabularExplainer. Local rules with positive weights support the predicted class and rules with
  negative weights oppose it.
- **Sample registry** (`results/sample_registry.json`): after final evaluation, 2–3 test UIDs are chosen (a correctly
  classified one, a misclassified one if any, and another correct one from a different class). The same UIDs are used
  for the preprocessing figures, SHAP and LIME. The true diagnosis is shown for comparison only and is never a model
  input.

## 19. Application demonstration (`app.py`)
`streamlit run app.py`. Enter a recording UID. The app finds the audio, preprocesses it, extracts features, loads the
chosen model from `models/model_registry.json` and shows the predicted class (only CONTROL, MCI or ADRD), class
probabilities, the waveform and spectrogram figure, and SHAP and LIME explanations. It never shows the true diagnosis
and displays a disclaimer that it is not a clinical tool. Unknown UIDs produce a clear error message.

## 20. Workflow
```
metadata + labels ─► diagnosis mapping (5 → 3) ─► integrity checks ─► train/val/test split
      │
      ▼
MP3 ─► mono 16 kHz ─► loudness norm ─► 80 Hz HPF ─► Wiener ─► Mahalanobis speech mask (pauses kept)
      │
      ▼
MFCC / PLP / prosodic / voice-quality ─► 3 cached feature sets + frame sequences
      │
      ├─► correlation, PCA, LDA (train-fitted)
      ▼
7 models × 3 feature sets = 21 configurations (validation Macro-F1 for selection)
      │
      ▼
test evaluation ─► model_results.csv + classification_report.md
      │
      ├─► PCA 90/95/99 % study (top-2 per feature set)
      ├─► SHAP + LIME on the sample UIDs
      ▼
best models + registry ─► Streamlit app
```

## 21. Folder structure and responsibility of every file
```
Project - ML/
├── 2_alzheimer_s_Dementia/      Dataset supplied by the faculty (read-only)
├── Sir - paper reference.pdf    Reference paper (TempoBoostNet)
├── main.ipynb                   The only notebook: runs the whole project, Sections 1–13
├── app.py                       Streamlit demo
├── requirements.txt             Python dependencies
├── instructions.txt             Step-by-step commands for Colab and Windows
├── README.md                    This file
├── src/
│   ├── utils.py                 Paths, diagnosis mapping, dataset loading and checks, splitting, seed, GPU detection
│   ├── data_analysis.py         Dataset exploration figures and dataset_summary.md
│   ├── audio_preprocessing.py   Loading, normalisation, high-pass, Wiener filter, Mahalanobis silence detection, figure
│   ├── feature_extraction.py    MFCC, PLP, prosodic and voice-quality features; caching
│   ├── models.py                The seven model definitions (sklearn, XGBoost, PyTorch)
│   ├── training.py              Training of the 21 configurations, deep-learning loop, saving/loading models
│   ├── evaluation.py            Metrics, comparison figures, model_results.csv, classification_report.md
│   ├── feature_analysis.py      Correlation heatmaps, PCA/LDA, PCA dimensionality study
│   └── explainability.py        Sample registry, SHAP and LIME
├── features/                    (created) cached feature CSV/NPZ files
├── models/                      (filled in Section 12) best models + model_registry.json
└── results/
    ├── dataset_analysis/        class/demographic/language-corpus figures, dataset_summary.md, data_splits.csv
    ├── preprocessing/           preprocessing figures and cleaned WAVs of the sample UIDs
    ├── feature_analysis/        correlation, PCA, LDA, dimensionality figures and feature_analysis.md
    ├── evaluation/              predictions, training summary/curves, comparison, confusion matrices, ROC
    ├── explainability/          SHAP and LIME figures, explainability_report.md
    ├── sample_registry.json     the 2–3 selected sample UIDs
    ├── classification_report.md main report (generated)
    └── model_results.csv        all metrics for the 21 configurations (generated)
```

## 22. Hardware and software requirements
- Python 3.10–3.12; packages in `requirements.txt` (PyTorch, scikit-learn, XGBoost, librosa, Parselmouth, SHAP, LIME,
  Streamlit, ...).
- **Google Colab** with an NVIDIA T4 GPU (recommended), **or** a local PC with an NVIDIA RTX 4060 (8 GB), **or** CPU only
  (deep models are much slower). The GPU is detected automatically; nothing is hard-coded.
- About 2 GB of free disk space for the feature cache, models and results.

## 23. How to execute
See `instructions.txt` for the full commands. In short:
1. Colab: upload the project folder to Google Drive, open `main.ipynb`, select a T4 GPU and choose *Run all*.
   Locally: `pip install -r requirements.txt`, then `jupyter notebook main.ipynb`.
2. After Section 12: `streamlit run app.py`.

## 24. Limitations
- No speaker ID exists, so speaker independence across partitions cannot be guaranteed (grouping is by UID).
- Corpus is strongly confounded with the diagnosis. It is excluded as an input, but channel and recording differences
  between corpora can still be learned from the audio; the per-corpus table in the report helps to judge this.
- Mixed languages (English, Spanish, Mandarin) and short recordings (~16 s) limit how many prosodic cues are available.
- The TempoBoostNet implementation is adapted (see Section 12) and does not reproduce the paper's reported results.
