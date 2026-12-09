# Explainability Report (SHAP and LIME)
_Generated: 2026-12-09 11:00_

- Task: binary, class 0 = CONTROL, class 1 = Cognitive Impairment (MCI + ADRD) (positive class).
- Explained model: **PLP + SVM** (best classical model by validation Macro-F1)
- SHAP explainer: PermutationExplainer (probability units); plotted feature values: original units (median-imputed)
- LIME: LimeTabularExplainer (training data as reference distribution, 3000 perturbations)
- All SHAP values and LIME weights are expressed towards **Cognitive Impairment**: positive values push the prediction towards Cognitive Impairment, negative values towards CONTROL.
- Feature names: 'MFCC c3 mean' = static coefficient 3, 'MFCC delta c3 mean' = its first-order temporal derivative, 'MFCC delta-delta c3 mean' = its second-order derivative (same for PLP).
- Figures: shap_feature_importance.png, shap_group_importance.png, shap_summary_COGNITIVE_IMPAIRMENT.png, shap_waterfall_<UID>.png, lime_<UID>.png, ../preprocessing/preprocessing_<UID>.png
- Feature importance describes what this model relied on for its predictions; it does not show a causal or clinical relationship between a feature and a diagnosis.

## SHAP importance by feature group

| Group | Features | Total mean abs SHAP | Mean per feature | Share of total |
| --- | --- | --- | --- | --- |
| PLP static | 26 | 0.2803 | 0.0108 | 31.8% |
| PLP delta | 26 | 0.2073 | 0.0080 | 23.5% |
| PLP delta-delta | 26 | 0.1630 | 0.0063 | 18.5% |
| Prosodic | 17 | 0.1622 | 0.0095 | 18.4% |
| Voice quality | 5 | 0.0373 | 0.0075 | 4.2% |
| Demographics | 2 | 0.0300 | 0.0150 | 3.4% |

## UID zmez - correctly classified CONTROL
- True label (shown for academic comparison only, never used as an input): CONTROL
- Predicted label: **CONTROL** (CONTROL 0.909, Cognitive Impairment 0.091)
- Prediction is correct

SHAP - features pushing towards Cognitive Impairment:
  - PLP delta c12 std = 0.00319 (SHAP +0.0296)
  - PLP delta c9 std = 0.005232 (SHAP +0.0193)
  - PLP c4 std = 0.08687 (SHAP +0.0178)
  - PLP delta-delta c12 std = 0.002078 (SHAP +0.0166)
  - PLP delta-delta c6 std = 0.00507 (SHAP +0.0131)

SHAP - features pushing towards CONTROL:
  - PLP c12 std = 0.02051 (SHAP -0.0408)
  - PLP delta c11 std = 0.003615 (SHAP -0.0374)
  - PLP c10 mean = -0.00662 (SHAP -0.0333)
  - pros_energy_mean_db = -35.68 (SHAP -0.0304)
  - PLP delta c10 std = 0.004212 (SHAP -0.0298)

LIME - local rules (weight > 0 towards Cognitive Impairment, < 0 towards CONTROL):
  - PLP c8 mean > -0.02: -0.0527
  - PLP c12 std <= 0.02: -0.0455
  - PLP c10 mean > -0.01: -0.0411
  - PLP delta c11 std <= 0.00: -0.0401
  - PLP c4 std <= 0.10: +0.0377
  - PLP delta c12 std <= 0.00: +0.0365
  - PLP delta c5 mean > 0.00: +0.0357
  - PLP delta c1 mean <= -0.00: -0.0311
  - PLP delta c10 std <= 0.00: -0.0303
  - pros_energy_mean_db <= -32.59: -0.0302

## UID nmzp - correctly classified Cognitive Impairment
- True label (shown for academic comparison only, never used as an input): Cognitive Impairment
- Predicted label: **Cognitive Impairment** (CONTROL 0.129, Cognitive Impairment 0.871)
- Prediction is correct

SHAP - features pushing towards Cognitive Impairment:
  - PLP c0 std = 0.8495 (SHAP +0.0625)
  - pros_energy_std_db = 11.44 (SHAP +0.0476)
  - PLP c8 mean = -0.04676 (SHAP +0.0468)
  - PLP delta c5 mean = 0.0004359 (SHAP +0.0460)
  - PLP delta-delta c12 std = 0.002011 (SHAP +0.0289)

SHAP - features pushing towards CONTROL:
  - vq_shimmer_local = 0.08142 (SHAP -0.0374)
  - PLP delta-delta c0 std = 0.05236 (SHAP -0.0193)
  - pros_pause_mean_s = 0.375 (SHAP -0.0191)
  - vq_shimmer_apq3 = 0.02752 (SHAP -0.0106)
  - PLP c10 std = 0.03116 (SHAP -0.0097)

LIME - local rules (weight > 0 towards Cognitive Impairment, < 0 towards CONTROL):
  - PLP c8 mean <= -0.04: +0.0567
  - PLP c0 std > 0.67: +0.0460
  - PLP delta-delta c0 std > 0.04: -0.0383
  - PLP delta-delta c12 std <= 0.00: +0.0380
  - vq_shimmer_local <= 0.12: -0.0336
  - PLP delta c5 mean > 0.00: +0.0333
  - 78.00 < demo_age <= 81.00: +0.0328
  - PLP c3 std > 0.15: +0.0321
  - pros_energy_std_db > 9.42: +0.0319
  - pros_pause_max_s <= 0.78: +0.0311

## UID udld - misclassified CONTROL (predicted Cognitive Impairment)
- True label (shown for academic comparison only, never used as an input): CONTROL
- Predicted label: **Cognitive Impairment** (CONTROL 0.258, Cognitive Impairment 0.742)
- Prediction is incorrect

SHAP - features pushing towards Cognitive Impairment:
  - PLP delta c11 mean = 0.0003786 (SHAP +0.0478)
  - PLP delta c3 mean = 0.003776 (SHAP +0.0473)
  - PLP c8 mean = -0.04357 (SHAP +0.0257)
  - PLP delta c0 mean = 0.005026 (SHAP +0.0248)
  - PLP delta c7 mean = -0.000346 (SHAP +0.0234)

SHAP - features pushing towards CONTROL:
  - PLP delta c5 mean = -0.0009744 (SHAP -0.0350)
  - demo_age = 65 (SHAP -0.0261)
  - PLP c10 mean = -0.00628 (SHAP -0.0224)
  - pros_articulation_rate = 5.103 (SHAP -0.0206)
  - PLP c4 std = 0.1328 (SHAP -0.0198)

LIME - local rules (weight > 0 towards Cognitive Impairment, < 0 towards CONTROL):
  - PLP c8 mean <= -0.04: +0.0528
  - demo_age <= 69.00: -0.0459
  - PLP c10 mean > -0.01: -0.0452
  - PLP c2 mean <= -0.20: -0.0442
  - PLP c4 std > 0.12: -0.0438
  - PLP delta c12 std <= 0.00: +0.0431
  - PLP delta c5 mean <= -0.00: -0.0373
  - vq_shimmer_local > 0.16: +0.0363
  - pros_articulation_rate > 3.97: -0.0346
  - PLP delta-delta c12 std <= 0.00: +0.0343

## UID zbcp - misclassified Cognitive Impairment (predicted CONTROL)
- True label (shown for academic comparison only, never used as an input): Cognitive Impairment
- Predicted label: **CONTROL** (CONTROL 0.877, Cognitive Impairment 0.123)
- Prediction is incorrect

SHAP - features pushing towards Cognitive Impairment:
  - PLP c2 mean = -0.02352 (SHAP +0.0362)
  - PLP c12 std = 0.02476 (SHAP +0.0282)
  - PLP c4 std = 0.09711 (SHAP +0.0209)
  - demo_age = 81 (SHAP +0.0170)
  - PLP delta-delta c0 std = 0.03153 (SHAP +0.0137)

SHAP - features pushing towards CONTROL:
  - pros_speaking_rate = 3.067 (SHAP -0.0404)
  - PLP c0 std = 0.4133 (SHAP -0.0399)
  - PLP delta-delta c12 std = 0.002572 (SHAP -0.0375)
  - pros_energy_std_db = 5.733 (SHAP -0.0361)
  - PLP c10 mean = -0.01019 (SHAP -0.0286)

LIME - local rules (weight > 0 towards Cognitive Impairment, < 0 towards CONTROL):
  - PLP delta c5 mean <= -0.00: -0.0450
  - PLP c12 std > 0.02: +0.0446
  - PLP c2 mean > -0.07: +0.0410
  - PLP c10 mean > -0.01: -0.0396
  - pros_speaking_rate > 2.73: -0.0370
  - PLP c0 std <= 0.48: -0.0334
  - PLP delta-delta c12 std > 0.00: -0.0324
  - PLP c3 std <= 0.12: -0.0302
  - pros_energy_std_db <= 6.55: -0.0290
  - pros_energy_mean_db <= -32.59: -0.0276
