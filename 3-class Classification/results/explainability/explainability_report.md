# Explainability Report (SHAP and LIME)
_Generated: 2026-12-09 18:08_

- Task: three-class classification: CONTROL vs MCI vs ADRD (0 = CONTROL, 1 = MCI, 2 = ADRD = ProbableAD + AD + PPA).
- Explained model: **MFCC+PLP + Stacking** (best classical model by validation Macro-F1)
- SHAP explainer: PermutationExplainer (probability units); plotted feature values: original units (median-imputed)
- LIME: LimeTabularExplainer (training data as reference distribution, 3000 perturbations)
- SHAP values are computed for all three class outputs (per-class summary plots). The per-sample SHAP waterfall and LIME explanation are expressed towards the sample's **predicted class**: positive values push towards that class, negative values away from it.
- Feature names: 'MFCC c3 mean' = static coefficient 3, 'MFCC delta c3 mean' = its first-order temporal derivative, 'MFCC delta-delta c3 mean' = its second-order derivative (same for PLP).
- Figures: shap_feature_importance.png, shap_group_importance.png, shap_summary_CONTROL.png, shap_summary_MCI.png, shap_summary_ADRD.png, shap_waterfall_<UID>.png, lime_<UID>.png, ../preprocessing/preprocessing_<UID>.png
- Feature importance describes what this model relied on for its predictions; it does not show a causal or clinical relationship between a feature and a diagnosis.

## SHAP importance by feature group

| Group | Features | Total mean abs SHAP | Mean per feature | Share of total |
| --- | --- | --- | --- | --- |
| PLP static | 26 | 0.4018 | 0.0155 | 19.7% |
| MFCC static | 26 | 0.3520 | 0.0135 | 17.3% |
| Prosodic | 17 | 0.2745 | 0.0161 | 13.5% |
| PLP delta-delta | 26 | 0.2559 | 0.0098 | 12.5% |
| PLP delta | 26 | 0.2286 | 0.0088 | 11.2% |
| MFCC delta-delta | 26 | 0.2284 | 0.0088 | 11.2% |
| MFCC delta | 26 | 0.1963 | 0.0075 | 9.6% |
| Demographics | 2 | 0.0674 | 0.0337 | 3.3% |
| Voice quality | 5 | 0.0355 | 0.0071 | 1.7% |

## UID bvdl - correctly classified CONTROL
- True label (shown for academic comparison only, never used as an input): CONTROL
- Predicted label: **CONTROL** (CONTROL 0.707, MCI 0.079, ADRD 0.214)
- Prediction is correct

SHAP - features pushing towards CONTROL:
  - PLP c10 mean = -0.002477 (SHAP +0.0228)
  - pros_articulation_rate = 3.713 (SHAP +0.0214)
  - MFCC c9 std = 7.637 (SHAP +0.0208)
  - PLP c1 std = 0.185 (SHAP +0.0162)
  - MFCC c6 std = 9.583 (SHAP +0.0154)

SHAP - features pushing away from CONTROL:
  - MFCC delta-delta c0 std = 2.091 (SHAP -0.0091)
  - PLP delta-delta c7 mean = -9.188e-05 (SHAP -0.0080)
  - MFCC c8 std = 8.599 (SHAP -0.0053)
  - MFCC c8 mean = -5.051 (SHAP -0.0047)
  - PLP delta c8 std = 0.007623 (SHAP -0.0042)

LIME - local rules (weight > 0 towards CONTROL, < 0 away from it):
  - 3.44 < pros_articulation_rate <= 3.98: +0.0347
  - PLP c8 mean > -0.02: +0.0313
  - PLP c10 mean > -0.01: +0.0296
  - MFCC c9 std <= 8.11: +0.0275
  - MFCC c12 mean > 0.07: +0.0265
  - pros_pitch_max > 491.34: +0.0238
  - -32.51 < pros_energy_mean_db <= -28.72: +0.0210
  - PLP delta-delta c9 mean <= -0.00: +0.0204
  - PLP delta c5 mean <= -0.00: +0.0196
  - MFCC delta-delta c0 std <= 2.48: -0.0192

## UID uvnq - misclassified CONTROL (predicted MCI or ADRD)
- True label (shown for academic comparison only, never used as an input): CONTROL
- Predicted label: **MCI** (CONTROL 0.019, MCI 0.971, ADRD 0.010)
- Prediction is incorrect

SHAP - features pushing towards MCI:
  - PLP c0 std = 1.028 (SHAP +0.1154)
  - MFCC c9 std = 10.63 (SHAP +0.0649)
  - MFCC c0 std = 74.26 (SHAP +0.0599)
  - PLP delta c0 std = 0.1608 (SHAP +0.0411)
  - MFCC c12 mean = -6.654 (SHAP +0.0405)

SHAP - features pushing away from MCI:
  - pros_articulation_rate = 4.407 (SHAP -0.0169)
  - PLP delta-delta c4 std = 0.0116 (SHAP -0.0151)
  - MFCC c5 mean = -6.889 (SHAP -0.0142)
  - PLP delta-delta c12 std = 0.002486 (SHAP -0.0113)
  - MFCC delta-delta c6 std = 1.145 (SHAP -0.0106)

LIME - local rules (weight > 0 towards MCI, < 0 away from it):
  - pros_energy_mean_db > -25.83: +0.1056
  - MFCC c9 std > 9.57: +0.0564
  - PLP c12 std > 0.02: +0.0369
  - PLP c0 std > 0.67: +0.0350
  - MFCC c12 mean <= -3.12: +0.0341
  - MFCC c0 std > 51.14: +0.0341
  - MFCC c0 mean > -225.39: +0.0323
  - PLP delta-delta c12 std > 0.00: -0.0290
  - PLP delta c5 mean > 0.00: +0.0246
  - PLP c7 mean <= -0.05: +0.0232

## UID aikh - correctly classified MCI
- True label (shown for academic comparison only, never used as an input): MCI
- Predicted label: **MCI** (CONTROL 0.014, MCI 0.978, ADRD 0.007)
- Prediction is correct

SHAP - features pushing towards MCI:
  - PLP c0 std = 1.122 (SHAP +0.1255)
  - PLP delta c0 std = 0.1773 (SHAP +0.0680)
  - pros_energy_mean_db = -25.96 (SHAP +0.0657)
  - MFCC c0 std = 72.93 (SHAP +0.0367)
  - MFCC c2 std = 31.16 (SHAP +0.0326)

SHAP - features pushing away from MCI:
  - MFCC c12 mean = 8.787 (SHAP -0.0166)
  - MFCC delta-delta c9 mean = -0.006386 (SHAP -0.0158)
  - PLP delta c7 std = 0.01088 (SHAP -0.0138)
  - vq_shimmer_local = 0.07762 (SHAP -0.0099)
  - PLP delta-delta c4 std = 0.009917 (SHAP -0.0083)

LIME - local rules (weight > 0 towards MCI, < 0 away from it):
  - MFCC c0 std > 51.14: +0.0500
  - PLP c0 std > 0.67: +0.0450
  - PLP c5 mean > -0.10: +0.0403
  - demo_age <= 69.00: +0.0386
  - pros_pitch_max <= 369.57: +0.0377
  - MFCC c12 mean > 0.07: -0.0259
  - PLP delta c3 std > 0.02: +0.0246
  - PLP c10 mean <= -0.03: +0.0222
  - MFCC c10 mean <= -4.28: +0.0203
  - MFCC delta c6 mean <= -0.04: -0.0191

## UID zqyn - misclassified MCI (predicted CONTROL or ADRD)
- True label (shown for academic comparison only, never used as an input): MCI
- Predicted label: **ADRD** (CONTROL 0.190, MCI 0.100, ADRD 0.710)
- Prediction is incorrect

SHAP - features pushing towards ADRD:
  - PLP c0 mean = -1.858 (SHAP +0.0453)
  - pros_energy_std_db = 11.57 (SHAP +0.0410)
  - MFCC c2 mean = 36.46 (SHAP +0.0381)
  - PLP c1 std = 0.3608 (SHAP +0.0222)
  - MFCC c0 mean = -300.1 (SHAP +0.0177)

SHAP - features pushing away from ADRD:
  - MFCC c10 mean = 1.873 (SHAP -0.0153)
  - MFCC c6 std = 10.38 (SHAP -0.0089)
  - MFCC delta c12 mean = -0.04392 (SHAP -0.0083)
  - MFCC c8 std = 10.75 (SHAP -0.0078)
  - PLP delta c11 std = 0.004271 (SHAP -0.0074)

LIME - local rules (weight > 0 towards ADRD, < 0 away from it):
  - PLP c0 mean <= -1.55: +0.0420
  - pros_energy_mean_db <= -32.51: +0.0305
  - MFCC c0 mean <= -270.44: +0.0242
  - pros_pitch_min > 78.48: +0.0236
  - 78.00 < demo_age <= 81.00: +0.0208
  - pros_energy_std_db > 9.47: +0.0196
  - 2.94 < pros_articulation_rate <= 3.44: +0.0156
  - MFCC delta c12 mean <= -0.02: -0.0137
  - MFCC c2 std <= 18.38: +0.0115
  - MFCC c6 std <= 10.54: -0.0110

## UID mdit - correctly classified ADRD
- True label (shown for academic comparison only, never used as an input): ADRD
- Predicted label: **ADRD** (CONTROL 0.116, MCI 0.076, ADRD 0.807)
- Prediction is correct

SHAP - features pushing towards ADRD:
  - PLP c0 mean = -2.09 (SHAP +0.0506)
  - pros_energy_std_db = 10.82 (SHAP +0.0486)
  - MFCC c0 mean = -307.9 (SHAP +0.0277)
  - pros_energy_mean_db = -38.68 (SHAP +0.0262)
  - PLP delta c11 std = 0.005106 (SHAP +0.0248)

SHAP - features pushing away from ADRD:
  - MFCC delta c3 std = 3.176 (SHAP -0.0118)
  - PLP delta c1 mean = -0.0009161 (SHAP -0.0086)
  - MFCC delta-delta c3 std = 1.359 (SHAP -0.0072)
  - PLP delta c0 std = 0.09703 (SHAP -0.0063)
  - pros_pitch_min = 74.95 (SHAP -0.0058)

LIME - local rules (weight > 0 towards ADRD, < 0 away from it):
  - PLP c0 mean <= -1.55: +0.0444
  - pros_energy_mean_db <= -32.51: +0.0292
  - MFCC c0 mean <= -270.44: +0.0267
  - 69.00 < demo_age <= 78.00: -0.0217
  - PLP delta-delta c9 std > 0.00: +0.0174
  - PLP c10 mean <= -0.03: +0.0173
  - pros_articulation_rate <= 2.94: +0.0169
  - PLP delta-delta c7 std > 0.01: +0.0161
  - pros_energy_std_db > 9.47: +0.0156
  - MFCC delta-delta c3 std > 1.33: -0.0144

## UID ckbh - misclassified ADRD (predicted CONTROL or MCI)
- True label (shown for academic comparison only, never used as an input): ADRD
- Predicted label: **MCI** (CONTROL 0.025, MCI 0.952, ADRD 0.022)
- Prediction is incorrect

SHAP - features pushing towards MCI:
  - PLP c5 mean = -0.0646 (SHAP +0.0694)
  - PLP c10 mean = -0.04352 (SHAP +0.0533)
  - MFCC delta c0 std = 9.106 (SHAP +0.0401)
  - PLP c8 mean = -0.05647 (SHAP +0.0378)
  - PLP c0 std = 0.7952 (SHAP +0.0361)

SHAP - features pushing away from MCI:
  - MFCC c12 mean = 1.097 (SHAP -0.0178)
  - MFCC c9 std = 8.242 (SHAP -0.0133)
  - pros_energy_mean_db = -29.21 (SHAP -0.0111)
  - pros_pitch_max = 491.4 (SHAP -0.0069)
  - PLP delta-delta c0 std = 0.05125 (SHAP -0.0066)

LIME - local rules (weight > 0 towards MCI, < 0 away from it):
  - -32.51 < pros_energy_mean_db <= -28.72: -0.0468
  - PLP c0 std > 0.67: +0.0430
  - MFCC delta-delta c6 std <= 0.89: +0.0373
  - PLP c5 mean > -0.10: +0.0346
  - demo_age <= 69.00: +0.0329
  - PLP delta-delta c11 std <= 0.00: +0.0316
  - MFCC c0 std > 51.14: +0.0314
  - PLP delta-delta c10 std <= 0.00: +0.0286
  - pros_articulation_rate <= 2.94: +0.0274
  - MFCC c12 mean > 0.07: -0.0257
