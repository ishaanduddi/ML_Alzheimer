# Explainability Report (SHAP and LIME)
_Generated: 2026-12-09 13:02_

- Task: three-class classification: CONTROL vs MCI vs ADRD (0 = CONTROL, 1 = MCI, 2 = ADRD = ProbableAD + AD + PPA).
- Explained model: **MFCC + SVM** (best classical model by validation Macro-F1)
- SHAP explainer: PermutationExplainer (probability units); plotted feature values: original units (median-imputed)
- LIME: LimeTabularExplainer (training data as reference distribution, 3000 perturbations)
- SHAP values are computed for all three class outputs (per-class summary plots). The per-sample SHAP waterfall and LIME explanation are expressed towards the sample's **predicted class**: positive values push towards that class, negative values away from it.
- Feature names: 'MFCC c3 mean' = static coefficient 3, 'MFCC delta c3 mean' = its first-order temporal derivative, 'MFCC delta-delta c3 mean' = its second-order derivative (same for PLP).
- Figures: shap_feature_importance.png, shap_group_importance.png, shap_summary_CONTROL.png, shap_summary_MCI.png, shap_summary_ADRD.png, shap_waterfall_<UID>.png, lime_<UID>.png, ../preprocessing/preprocessing_<UID>.png
- Feature importance describes what this model relied on for its predictions; it does not show a causal or clinical relationship between a feature and a diagnosis.

## SHAP importance by feature group

| Group | Features | Total mean abs SHAP | Mean per feature | Share of total |
| --- | --- | --- | --- | --- |
| MFCC static | 26 | 0.6816 | 0.0262 | 32.9% |
| MFCC delta | 26 | 0.4602 | 0.0177 | 22.2% |
| MFCC delta-delta | 26 | 0.4211 | 0.0162 | 20.3% |
| Prosodic | 17 | 0.3508 | 0.0206 | 16.9% |
| Voice quality | 5 | 0.0834 | 0.0167 | 4.0% |
| Demographics | 2 | 0.0728 | 0.0364 | 3.5% |

## UID bvdl - correctly classified CONTROL
- True label (shown for academic comparison only, never used as an input): CONTROL
- Predicted label: **CONTROL** (CONTROL 0.918, MCI 0.004, ADRD 0.078)
- Prediction is correct

SHAP - features pushing towards CONTROL:
  - MFCC c9 std = 7.637 (SHAP +0.0246)
  - pros_energy_std_db = 5.659 (SHAP +0.0241)
  - MFCC delta-delta c11 std = 0.8952 (SHAP +0.0239)
  - MFCC c2 std = 12.22 (SHAP +0.0187)
  - MFCC delta-delta c8 std = 1.028 (SHAP +0.0166)

SHAP - features pushing away from CONTROL:
  - MFCC delta-delta c0 std = 2.091 (SHAP -0.0150)
  - vq_shimmer_local = 0.1558 (SHAP -0.0094)
  - MFCC c8 std = 8.599 (SHAP -0.0091)
  - demo_age = 80 (SHAP -0.0080)
  - MFCC c8 mean = -5.051 (SHAP -0.0067)

LIME - local rules (weight > 0 towards CONTROL, < 0 away from it):
  - MFCC c2 mean <= 7.39: +0.0439
  - MFCC c9 std <= 8.14: +0.0385
  - MFCC delta c5 mean <= -0.03: +0.0356
  - MFCC delta-delta c11 std > 0.82: +0.0346
  - MFCC delta-delta c8 std > 0.94: +0.0312
  - MFCC delta-delta c0 std <= 2.48: -0.0307
  - MFCC delta c3 mean > 0.05: -0.0268
  - MFCC c12 mean > 0.08: +0.0259
  - MFCC c0 std <= 40.33: +0.0246
  - MFCC delta-delta c9 std > 0.90: +0.0234

## UID uvnq - misclassified CONTROL (predicted MCI or ADRD)
- True label (shown for academic comparison only, never used as an input): CONTROL
- Predicted label: **MCI** (CONTROL 0.113, MCI 0.810, ADRD 0.077)
- Prediction is incorrect

SHAP - features pushing towards MCI:
  - MFCC delta c0 std = 11.07 (SHAP +0.1364)
  - MFCC c0 std = 74.26 (SHAP +0.1021)
  - MFCC c2 std = 34.81 (SHAP +0.0501)
  - MFCC c10 mean = -8.038 (SHAP +0.0423)
  - MFCC c12 mean = -6.654 (SHAP +0.0350)

SHAP - features pushing away from MCI:
  - MFCC delta c10 std = 1.479 (SHAP -0.0204)
  - MFCC delta-delta c2 std = 2.036 (SHAP -0.0172)
  - MFCC delta-delta c10 std = 0.9028 (SHAP -0.0163)
  - MFCC delta c7 mean = -0.03058 (SHAP -0.0146)
  - MFCC delta-delta c9 std = 0.9472 (SHAP -0.0138)

LIME - local rules (weight > 0 towards MCI, < 0 away from it):
  - MFCC c10 mean <= -4.28: +0.0501
  - pros_energy_mean_db > -25.82: +0.0428
  - MFCC delta c9 std > 1.50: +0.0394
  - MFCC delta c6 mean <= -0.04: -0.0390
  - MFCC c12 mean <= -3.03: +0.0377
  - MFCC c9 std > 9.58: +0.0355
  - MFCC delta c7 mean <= -0.03: -0.0334
  - MFCC delta c0 std > 7.80: +0.0325
  - MFCC c0 std > 51.07: +0.0317
  - MFCC c4 mean <= -3.51: +0.0311

## UID fwwx - correctly classified MCI
- True label (shown for academic comparison only, never used as an input): MCI
- Predicted label: **MCI** (CONTROL 0.085, MCI 0.892, ADRD 0.023)
- Prediction is correct

SHAP - features pushing towards MCI:
  - MFCC c12 mean = -5.489 (SHAP +0.0903)
  - MFCC c0 mean = -201.8 (SHAP +0.0869)
  - MFCC c5 mean = 3.759 (SHAP +0.0551)
  - MFCC delta-delta c2 std = 1.215 (SHAP +0.0433)
  - MFCC c4 mean = -8.536 (SHAP +0.0428)

SHAP - features pushing away from MCI:
  - MFCC delta c9 std = 1.239 (SHAP -0.0290)
  - MFCC c2 mean = 1.147 (SHAP -0.0236)
  - MFCC c9 std = 7.915 (SHAP -0.0227)
  - MFCC c10 mean = -1.292 (SHAP -0.0181)
  - MFCC delta-delta c0 mean = -0.2657 (SHAP -0.0178)

LIME - local rules (weight > 0 towards MCI, < 0 away from it):
  - pros_pitch_max <= 367.65: +0.0544
  - MFCC c0 mean > -224.91: +0.0511
  - MFCC c12 mean <= -3.03: +0.0460
  - MFCC delta c7 mean > 0.03: +0.0448
  - MFCC c4 mean <= -3.51: +0.0384
  - MFCC delta-delta c2 std <= 1.28: +0.0345
  - MFCC c5 mean > 0.70: +0.0319
  - pros_articulation_rate <= 2.95: +0.0298
  - MFCC c3 mean <= 9.83: +0.0280
  - MFCC delta c9 std <= 1.25: -0.0268

## UID znkr - misclassified MCI (predicted CONTROL or ADRD)
- True label (shown for academic comparison only, never used as an input): MCI
- Predicted label: **CONTROL** (CONTROL 0.782, MCI 0.033, ADRD 0.184)
- Prediction is incorrect

SHAP - features pushing towards CONTROL:
  - MFCC c12 mean = 5.167 (SHAP +0.0649)
  - demo_age = 69 (SHAP +0.0336)
  - pros_speaking_rate = 3.161 (SHAP +0.0297)
  - pros_pitch_max = 497.1 (SHAP +0.0241)
  - pros_energy_std_db = 6.223 (SHAP +0.0233)

SHAP - features pushing away from CONTROL:
  - MFCC c12 std = 8.222 (SHAP -0.0305)
  - MFCC delta c12 mean = 0.02241 (SHAP -0.0175)
  - MFCC c10 mean = -4.111 (SHAP -0.0167)
  - MFCC delta c12 std = 1.312 (SHAP -0.0152)
  - MFCC delta c9 mean = 0.03687 (SHAP -0.0148)

LIME - local rules (weight > 0 towards CONTROL, < 0 away from it):
  - demo_age <= 69.00: +0.0365
  - MFCC c7 mean <= -6.67: +0.0360
  - MFCC c12 std > 7.58: -0.0310
  - pros_energy_mean_db > -25.82: -0.0281
  - MFCC delta c1 mean <= -0.03: +0.0259
  - MFCC delta-delta c9 mean > 0.01: -0.0253
  - pros_speaking_rate > 2.73: +0.0238
  - MFCC c12 mean > 0.08: +0.0234
  - MFCC c4 mean > 5.70: +0.0225
  - MFCC delta c12 std > 1.25: -0.0201

## UID pcto - correctly classified ADRD
- True label (shown for academic comparison only, never used as an input): ADRD
- Predicted label: **ADRD** (CONTROL 0.279, MCI 0.020, ADRD 0.701)
- Prediction is correct

SHAP - features pushing towards ADRD:
  - MFCC c0 mean = -295 (SHAP +0.0366)
  - pros_energy_std_db = 9.733 (SHAP +0.0300)
  - MFCC delta c12 mean = 0.0269 (SHAP +0.0225)
  - pros_pitch_std = 73.74 (SHAP +0.0213)
  - MFCC delta c9 mean = 0.07067 (SHAP +0.0206)

SHAP - features pushing away from ADRD:
  - MFCC c2 mean = 2.532 (SHAP -0.0263)
  - MFCC c12 std = 6.351 (SHAP -0.0219)
  - MFCC delta-delta c2 mean = 0.07629 (SHAP -0.0199)
  - MFCC delta c12 std = 1.029 (SHAP -0.0165)
  - MFCC c1 std = 25.11 (SHAP -0.0135)

LIME - local rules (weight > 0 towards ADRD, < 0 away from it):
  - pros_energy_std_db > 9.42: +0.0433
  - MFCC c2 mean <= 7.39: -0.0320
  - MFCC c0 mean <= -270.87: +0.0305
  - MFCC c3 mean <= 9.83: -0.0287
  - MFCC delta-delta c2 mean > 0.03: -0.0239
  - pros_speaking_rate <= 2.03: +0.0193
  - pros_speech_duration_s <= 15.18: +0.0159
  - MFCC delta c12 mean > 0.01: +0.0154
  - MFCC delta-delta c3 std <= 1.13: +0.0143
  - pros_pitch_mean > 179.64: +0.0143

## UID zbcp - misclassified ADRD (predicted CONTROL or MCI)
- True label (shown for academic comparison only, never used as an input): ADRD
- Predicted label: **CONTROL** (CONTROL 0.840, MCI 0.005, ADRD 0.154)
- Prediction is incorrect

SHAP - features pushing towards CONTROL:
  - pros_energy_std_db = 5.733 (SHAP +0.0390)
  - MFCC delta-delta c11 std = 0.8683 (SHAP +0.0307)
  - pros_speaking_rate = 3.067 (SHAP +0.0265)
  - MFCC c9 mean = -4.267 (SHAP +0.0210)
  - MFCC c10 mean = -0.4706 (SHAP +0.0195)

SHAP - features pushing away from CONTROL:
  - demo_age = 81 (SHAP -0.0160)
  - MFCC c1 mean = 60.71 (SHAP -0.0144)
  - pros_pitch_max = 325.3 (SHAP -0.0140)
  - MFCC c2 mean = 20.15 (SHAP -0.0130)
  - MFCC c7 mean = 0.02399 (SHAP -0.0123)

LIME - local rules (weight > 0 towards CONTROL, < 0 away from it):
  - pros_energy_mean_db <= -32.59: +0.0508
  - MFCC c9 mean <= -4.01: +0.0426
  - MFCC delta-delta c11 std > 0.82: +0.0421
  - pros_pitch_max <= 367.65: -0.0415
  - MFCC c7 mean > -0.76: -0.0340
  - MFCC delta c0 std <= 5.75: +0.0291
  - pros_pitch_min > 78.24: +0.0273
  - 2.48 < MFCC delta-delta c0 std <= 2.86: -0.0264
  - MFCC delta-delta c6 std > 1.05: +0.0236
  - pros_speaking_rate > 2.73: +0.0228
