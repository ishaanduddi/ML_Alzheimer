# explainability.py
# SHAP and LIME explanations (binary task: 0 = CONTROL, 1 = Cognitive Impairment = MCI + ADRD;
# explanations are always expressed towards the POSITIVE class, Cognitive Impairment) for the
# selected classical model, plus the registry of the four explanation samples that are reused for
# the preprocessing figures, SHAP and LIME.
#
# Which model is explained? SHAP/LIME tabular explanations need named, fixed-length input features
# (e.g. "pros_pause_mean_s"). The sequence models (CNN-LSTM, CNN-BiLSTM-Attention, TempoBoostNet) take
# frame-level matrices where one input (one coefficient in one 10 ms frame) has no clear meaning, so the
# explained model is the best CLASSICAL model by validation Macro-F1. When the overall best model is a
# classical model this is the final selected model itself; otherwise the notebook says so.
#
# The four samples (selected from the TEST set after the final model selection, using that model's
# stored test predictions only): one correctly classified CONTROL, one correctly classified Cognitive
# Impairment, one misclassified CONTROL and one misclassified Cognitive Impairment recording. A category
# without an eligible test recording is reported - never filled with a sample from another split.
#
# The true diagnosis is never given to the model or the explainers; it is only written next to the
# prediction for academic comparison. Feature importance shows what the MODEL relied on; it is not
# evidence of a causal or clinical relationship.

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from audio_preprocessing import plot_preprocessing_stages, preprocess_audio, save_cleaned_audio
from feature_extraction import load_feature_set
from models import CLASSICAL_MODELS, TREE_MODELS
from training import build_tabular_dataset, find_model_dir, load_model_artifacts
from utils import (CLASS_COLORS, CLASS_KEYS, CLASS_NAMES, FIGURE_DPI, ID_TO_CLASS, NEGATIVE_CLASS, POSITIVE_CLASS,
                   POSITIVE_CLASS_DESCRIPTION, POSITIVE_CLASS_NAME, PROBABILITY_COLUMNS, RANDOM_STATE,
                   feature_display_name, feature_group_name, load_sample_registry, save_figure,
                   save_sample_registry)

POSITIVE_KEY = CLASS_KEYS[POSITIVE_CLASS]

# (category id, description, true class id, predicted class id)
SAMPLE_CATEGORIES = [
    ("correct_CONTROL", "correctly classified CONTROL", NEGATIVE_CLASS, NEGATIVE_CLASS),
    ("correct_COGNITIVE_IMPAIRMENT", "correctly classified Cognitive Impairment", POSITIVE_CLASS, POSITIVE_CLASS),
    ("misclassified_CONTROL", "misclassified CONTROL (predicted Cognitive Impairment)", NEGATIVE_CLASS, POSITIVE_CLASS),
    ("misclassified_COGNITIVE_IMPAIRMENT", "misclassified Cognitive Impairment (predicted CONTROL)",
     POSITIVE_CLASS, NEGATIVE_CLASS),
]


def display_names(feature_names):
    return [feature_display_name(name) for name in feature_names]


# ---------------------------------------------------------------------------
# Sample registry
# ---------------------------------------------------------------------------
def select_explainable_model(results):
    """Best classical model by validation Macro-F1 (never by test results)."""
    classical = results[results["model"].isin(CLASSICAL_MODELS)]
    explained = classical.sort_values("val_macro_f1", ascending=False).iloc[0]
    overall = results.sort_values("val_macro_f1", ascending=False).iloc[0]
    if (overall["feature_set"], overall["model"]) != (explained["feature_set"], explained["model"]):
        print(f"Note: the overall best model ({overall['feature_set']} + {overall['model']}) uses frame-level "
              "sequences, which tabular SHAP/LIME cannot explain; the best classical model is explained instead.")
    return explained


def select_sample_uids(predictions, feature_set, model_name):
    """
    Four TEST samples of the explained model, one per category in SAMPLE_CATEGORIES. Within a category
    the recording with the highest probability for its predicted class is taken (ties: smallest UID).
    Returns (samples, unavailable) - unavailable lists the categories without an eligible recording.
    """
    test = predictions[(predictions["feature_set"] == feature_set) & (predictions["model"] == model_name)
                       & (predictions["split_set"] == "test")].copy()
    if test.empty:
        raise ValueError(f"No test predictions for {feature_set} + {model_name}.")
    probabilities = test[PROBABILITY_COLUMNS].to_numpy()
    test["predicted_label"] = (probabilities[:, POSITIVE_CLASS] > 0.5).astype(int)
    test["confidence"] = np.where(test["predicted_label"] == POSITIVE_CLASS, probabilities[:, POSITIVE_CLASS],
                                  probabilities[:, NEGATIVE_CLASS])
    test = test.sort_values(["confidence", "uid"], ascending=[False, True])

    samples, unavailable = [], []
    for category, description, true_id, predicted_id in SAMPLE_CATEGORIES:
        eligible = test[(test["true_label"] == true_id) & (test["predicted_label"] == predicted_id)]
        if eligible.empty:
            unavailable.append({"category": category, "description": description,
                                "reason": f"no test recording of {feature_set} + {model_name} is {description}"})
            print(f"  Category '{description}' is UNAVAILABLE: no eligible test recording.")
            continue
        row = eligible.iloc[0]
        samples.append({"uid": row["uid"], "category": category, "role": description,
                        "selected_with_model": f"{feature_set} + {model_name}",
                        "true_class": ID_TO_CLASS[int(row["true_label"])],
                        "predicted_class": ID_TO_CLASS[int(row["predicted_label"])],
                        "correct": bool(true_id == predicted_id),
                        "probabilities": {name: float(p) for name, p in zip(CLASS_NAMES, row[PROBABILITY_COLUMNS])},
                        "confidence": float(row["confidence"])})
    return samples, unavailable


def get_or_create_sample_registry(paths, predictions, feature_set, model_name):
    """
    Reuse the saved registry so the same UIDs are used everywhere in the project. It is rebuilt if it was
    created with a different model or by an older (three-class) version without sample categories.
    Returns (samples, unavailable_categories).
    """
    from utils import load_unavailable_sample_categories

    samples = load_sample_registry(paths)
    current_model = f"{feature_set} + {model_name}"
    if samples and (any(s.get("selected_with_model") != current_model for s in samples)
                    or any("category" not in s for s in samples)):
        print(f"  Saved samples belong to another model or project version - selecting new samples for {current_model}.")
        samples = None
    if samples is None:
        samples, unavailable = select_sample_uids(predictions, feature_set, model_name)
        save_sample_registry(samples, paths, unavailable)
    else:
        unavailable = load_unavailable_sample_categories(paths)
    for sample in samples:
        print(f"  {sample['uid']}: {sample['role']} (true {sample['true_class']}, predicted {sample['predicted_class']})")
    for item in unavailable:
        print(f"  UNAVAILABLE: {item['description']} - {item['reason']}")
    return samples, unavailable


def save_sample_preprocessing_figures(paths, samples, split_table):
    """
    Preprocessing figure (and cleaned WAV) for each registry UID - the same recordings as SHAP/LIME.
    A recording that cannot be processed is reported and skipped (no misleading figure).
    """
    audio_paths = dict(zip(split_table["uid"], split_table["audio_path"]))
    saved = []
    for sample in samples:
        uid = sample["uid"]
        audio_path = audio_paths.get(uid)
        if not isinstance(audio_path, str):
            print(f"  Audio file for {uid} not found - preprocessing figure skipped.")
            continue
        try:
            result = preprocess_audio(audio_path)
        except Exception as error:
            print(f"  Preprocessing failed for {uid} ({error}) - figure skipped.")
            continue
        subtitle = (f"{sample['role']} | true {sample['true_class']}, predicted {sample['predicted_class']} "
                    f"({sample['selected_with_model']})")
        output = paths.preprocessing_dir / f"preprocessing_{uid}.png"
        fig = plot_preprocessing_stages(audio_path, uid, output, result=result, subtitle=subtitle)
        plt.close(fig)
        save_cleaned_audio(result, paths.preprocessing_dir / f"{uid}_cleaned.wav")
        saved.append(output)
        print(f"Saved preprocessing figure for {uid} ({sample['role']})")
    return saved


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------
def _two_class_values(values, n_features):
    """
    SHAP output of any SHAP version / model type -> (samples, features, 2) with column 1 = Cognitive
    Impairment. A single output (e.g. binary XGBoost: log-odds of class 1) gives class 0 = -value, which is
    exact in log-odds units (the log-odds of CONTROL is the negative log-odds of Cognitive Impairment).
    """
    if isinstance(values, list):
        values = np.stack(values, axis=-1) if len(values) > 1 else np.asarray(values[0])
    values = np.asarray(values, dtype=float)
    if values.ndim == 2:
        return np.stack([-values, values], axis=-1)
    if values.ndim == 3 and values.shape[1] != n_features and values.shape[2] == n_features:
        values = np.transpose(values, (1, 2, 0))
    return values


def _two_class_base(expected_value, n_samples):
    expected = np.asarray(expected_value, dtype=float).reshape(-1)
    if expected.size == 1:
        expected = np.array([-expected[0], expected[0]])
    return np.tile(expected.reshape(1, -1), (n_samples, 1))


def _uses_tree_explainer(pipeline, model_name):
    preprocessor = pipeline.named_steps["preprocessor"]
    has_pca = isinstance(preprocessor, Pipeline) and "pca" in preprocessor.named_steps
    return model_name in TREE_MODELS and not has_pca


def compute_shap_values(pipeline, model_name, X_background, X_explain):
    """
    TreeExplainer for XGBoost / Random Forest / Decision Tree: it explains the tree model on the
    TRANSFORMED input (imputed + standardised, exactly what the trees saw); each transformed column is
    still one named feature. A model-agnostic Permutation explainer on predict_proba of the whole pipeline
    for SVM, Logistic Regression and Stacking (and for any pipeline with PCA, where TreeExplainer would
    explain principal components instead of named features); it explains the imputed original-unit input.
    Use shap_input_matrix() to get the matrix that belongs to these values for plotting.
    Returns (values (n, features, 2), base_values (n, 2), explainer_name); column 1 = Cognitive Impairment.
    """
    n_features = X_explain.shape[1]
    if _uses_tree_explainer(pipeline, model_name):
        explainer = shap.TreeExplainer(pipeline.named_steps["model"])
        transformed = pipeline.named_steps["preprocessor"].transform(X_explain)   # same transform as in training
        values = _two_class_values(explainer.shap_values(transformed), n_features)
        base = _two_class_base(explainer.expected_value, len(X_explain))
        name = "TreeExplainer" + (" (log-odds units)" if model_name == "XGBoost" else " (probability units)")
    else:
        masker = shap.maskers.Independent(X_background, max_samples=50)
        explainer = shap.explainers.Permutation(pipeline.predict_proba, masker, seed=RANDOM_STATE)
        explanation = explainer(X_explain, max_evals=2 * n_features + 1)
        values = _two_class_values(explanation.values, n_features)
        base = _two_class_base(np.asarray(explanation.base_values)[0], len(X_explain)) \
            if np.asarray(explanation.base_values).ndim == 2 and np.asarray(explanation.base_values).shape[1] == 1 \
            else np.asarray(explanation.base_values, dtype=float).reshape(len(X_explain), -1)
        name = "PermutationExplainer (probability units)"
    if values.shape[:2] != (len(X_explain), n_features) or values.shape[2] != 2:
        raise ValueError(f"SHAP values have shape {values.shape}; expected ({len(X_explain)}, {n_features}, 2).")
    return values, base, name


def shap_input_matrix(pipeline, model_name, X):
    """
    The feature matrix the SHAP explainer actually evaluated (used to colour / annotate the SHAP plots):
    standardised values for TreeExplainer models, imputed original units for the Permutation explainer.
    Returns (matrix, description of the units).
    """
    if _uses_tree_explainer(pipeline, model_name):
        return pipeline.named_steps["preprocessor"].transform(X), "standardised values (as seen by the model)"
    return X, "original units (median-imputed)"


def plot_shap_importance(values, feature_names, output_path, top_n=15):
    """Mean |SHAP value| towards Cognitive Impairment per feature (top_n features)."""
    names = display_names(feature_names)
    importance = np.abs(values[:, :, POSITIVE_CLASS]).mean(axis=0)
    order = importance.argsort()[::-1][:top_n][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(order) + 1.5))
    ax.barh(np.arange(len(order)), importance[order], color=CLASS_COLORS[POSITIVE_CLASS_NAME])
    ax.set_yticks(np.arange(len(order)), [names[i] for i in order])
    ax.set_xlabel(f"Mean |SHAP value| (output: {POSITIVE_CLASS_NAME})")
    ax.set_title("SHAP feature importance")
    ax.grid(axis="x", alpha=0.3)
    save_figure(fig, output_path)


def plot_shap_summary(values, X_display, feature_names, output_dir, units="", top_n=15):
    """
    Beeswarm summary for the positive class: how feature values push the prediction towards Cognitive
    Impairment (positive SHAP) or CONTROL (negative SHAP). X_display must be the matrix the explainer
    evaluated (shap_input_matrix), so every point's colour is the value that produced its SHAP value.
    """
    if X_display.shape != values.shape[:2]:
        raise ValueError(f"X_display {X_display.shape} does not match the SHAP values {values.shape[:2]}.")
    plt.figure()
    shap.summary_plot(values[:, :, POSITIVE_CLASS], X_display, feature_names=display_names(feature_names),
                      max_display=top_n, show=False)
    plt.title(f"SHAP summary - contribution towards {POSITIVE_CLASS_NAME}\n(colour = feature value, {units})",
              fontsize=10)
    output = output_dir / f"shap_summary_{POSITIVE_KEY}.png"
    plt.savefig(output, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close("all")
    return output


def plot_shap_waterfall(values, base_value, data, feature_names, title, output_path, top_n=12):
    """`data` = the explained sample in the same representation the SHAP values were computed on."""
    explanation = shap.Explanation(values=values, base_values=base_value, data=data,
                                   feature_names=display_names(feature_names))
    plt.figure()
    shap.plots.waterfall(explanation, max_display=top_n, show=False)
    fig = plt.gcf()
    fig.suptitle(title, fontsize=10)
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close("all")


def shap_group_importance(values, feature_names):
    """
    Mean |SHAP| (towards Cognitive Impairment) summed over the features of each group (MFCC / PLP static,
    delta, delta-delta, prosodic, voice quality, demographics). 'mean_per_feature' divides by the group
    size, because larger groups collect more total importance simply by having more features.
    """
    values = np.asarray(values)
    positive = values[:, :, POSITIVE_CLASS] if values.ndim == 3 else values
    per_feature = np.abs(positive).mean(axis=0)
    table = pd.DataFrame({"group": [feature_group_name(n) for n in feature_names], "importance": per_feature})
    table = table.groupby("group", sort=False)["importance"].agg(total="sum", n_features="count").reset_index()
    table["mean_per_feature"] = table["total"] / table["n_features"]
    table["share_of_total"] = table["total"] / table["total"].sum()
    return table.sort_values("total", ascending=False).reset_index(drop=True)


def plot_shap_group_importance(group_table, output_path):
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(group_table) + 1.2))
    order = group_table.iloc[::-1]
    ax.barh(order["group"], order["total"], color="#4C72B0")
    ax.set_xlabel("Sum of mean |SHAP value| over the group's features")
    ax.set_title(f"SHAP importance by feature group (output: {POSITIVE_CLASS_NAME})")
    ax.grid(axis="x", alpha=0.3)
    return save_figure(fig, output_path)


def top_contributions(values, data, feature_names, n=5):
    """Features pushing towards (positive) and away from (negative) the explained class."""
    order = np.argsort(values)
    supporting = [(feature_display_name(feature_names[i]), float(data[i]), float(values[i]))
                  for i in order[::-1][:n] if values[i] > 0]
    opposing = [(feature_display_name(feature_names[i]), float(data[i]), float(values[i]))
                for i in order[:n] if values[i] < 0]
    return supporting, opposing


# ---------------------------------------------------------------------------
# LIME
# ---------------------------------------------------------------------------
def build_lime_explainer(X_train, feature_names):
    """LIME on the model's input features (median-imputed); rules use the readable feature names."""
    if X_train.shape[1] != len(feature_names):
        raise ValueError(f"{len(feature_names)} feature names for {X_train.shape[1]} model inputs.")
    return LimeTabularExplainer(X_train, feature_names=display_names(feature_names), class_names=CLASS_NAMES,
                                mode="classification", discretize_continuous=True,
                                random_state=RANDOM_STATE)


def explain_with_lime(explainer, predict_proba, x, predicted_class=POSITIVE_CLASS, num_features=10):
    """
    Returns (list of (rule, weight), matplotlib figure) for the explained class (default: Cognitive
    Impairment). Positive weight pushes towards that class, negative weight towards the other class.
    """
    explanation = explainer.explain_instance(x, predict_proba, num_features=num_features,
                                             labels=(predicted_class,), num_samples=3000)
    fig = explanation.as_pyplot_figure(label=predicted_class)
    fig.set_size_inches(9, 5)
    return explanation.as_list(label=predicted_class), fig


# ---------------------------------------------------------------------------
# Full explainability run (SHAP and LIME sections)
# ---------------------------------------------------------------------------
def run_explainability(paths, split_table, results, predictions, n_summary_samples=80):
    """
    SHAP for the explained model (summary, importance, group importance) and, for each of the four
    registry samples, a SHAP waterfall and a LIME explanation towards Cognitive Impairment.
    Returns the list of samples (the same UIDs are used for the preprocessing figures).
    """
    output_dir = paths.explainability_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = select_explainable_model(results)
    feature_set, model_name = selected["feature_set"], selected["model"]
    print(f"Explained model: {feature_set} + {model_name} (validation Macro-F1 {selected['val_macro_f1']:.4f})")

    artifacts = load_model_artifacts(find_model_dir(paths, feature_set, model_name))
    pipeline = artifacts["pipeline"]
    feature_names = artifacts["info"]["feature_columns"]

    data = build_tabular_dataset(load_feature_set(paths, feature_set), split_table)
    X_train_raw, X_test_raw = _align_columns(data, feature_names)
    n_inputs = getattr(pipeline, "n_features_in_", None)
    if n_inputs is not None and n_inputs != len(feature_names):
        raise ValueError(f"The saved model expects {n_inputs} inputs but has {len(feature_names)} feature names.")

    # Model input values: the model's OWN training-fitted imputer when it has one (all models except
    # Stacking, whose base models impute internally); otherwise an imputer with the training medians.
    imputer = _model_imputer(pipeline)
    if imputer is None:
        imputer = SimpleImputer(strategy="median").fit(X_train_raw)
    X_train = imputer.transform(X_train_raw)
    X_test = imputer.transform(X_test_raw)
    test_uids = list(data["test"]["uids"])
    print(f"Model inputs: {len(feature_names)} features")

    print("Sample registry (test set, four categories):")
    samples, unavailable = get_or_create_sample_registry(paths, predictions, feature_set, model_name)
    sample_rows = [test_uids.index(s["uid"]) for s in samples]

    # Tree SHAP is fast enough for the whole test set; permutation SHAP uses a subset (+ the samples).
    if _uses_tree_explainer(pipeline, model_name):
        explain_rows = list(range(len(X_test)))
    else:
        rng = np.random.default_rng(RANDOM_STATE)
        subset = rng.choice(len(X_test), size=min(n_summary_samples, len(X_test)), replace=False).tolist()
        explain_rows = sorted(set(subset) | set(sample_rows))
    values, base_values, explainer_name = compute_shap_values(pipeline, model_name, X_train, X_test[explain_rows])
    X_display, units = shap_input_matrix(pipeline, model_name, X_test[explain_rows])
    print(f"SHAP computed with {explainer_name} on {len(explain_rows)} test samples; plots use {units}")

    plot_shap_importance(values, feature_names, output_dir / "shap_feature_importance.png")
    plot_shap_summary(values, X_display, feature_names, output_dir, units)
    group_table = shap_group_importance(values, feature_names)
    plot_shap_group_importance(group_table, output_dir / "shap_group_importance.png")
    group_table.to_csv(output_dir / "shap_group_importance.csv", index=False)

    lime_explainer = build_lime_explainer(X_train, feature_names)
    report_samples = []
    for sample, row in zip(samples, sample_rows):
        uid = sample["uid"]
        probabilities = pipeline.predict_proba(X_test[row:row + 1])[0]
        predicted = int(probabilities[POSITIVE_CLASS] > 0.5)
        position = explain_rows.index(row)
        shap_row = values[position, :, POSITIVE_CLASS]
        header = (f"UID {uid} - {sample['role']} | true {sample['true_class']}, predicted {ID_TO_CLASS[predicted]} "
                  f"(P({POSITIVE_CLASS_NAME}) = {probabilities[POSITIVE_CLASS]:.3f})")
        plot_shap_waterfall(shap_row, base_values[position, POSITIVE_CLASS], X_display[position], feature_names,
                            f"{header}\nSHAP towards {POSITIVE_CLASS_NAME}; feature values: {units}",
                            output_dir / f"shap_waterfall_{uid}.png")
        supporting, opposing = top_contributions(shap_row, X_display[position], feature_names)

        lime_weights, lime_fig = explain_with_lime(lime_explainer, pipeline.predict_proba, X_test[row], POSITIVE_CLASS)
        lime_fig.suptitle(f"{header}\nLIME towards {POSITIVE_CLASS_NAME} (negative weight = towards CONTROL)",
                          fontsize=9)
        lime_fig.savefig(output_dir / f"lime_{uid}.png", dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(lime_fig)

        report_samples.append({**sample, "model_probabilities": probabilities, "predicted_now": ID_TO_CLASS[predicted],
                               "shap_supporting": supporting, "shap_opposing": opposing, "lime": lime_weights})

    write_explainability_report(output_dir / "explainability_report.md", feature_set, model_name,
                                explainer_name, units, report_samples, unavailable, group_table)
    return samples


def _align_columns(data, feature_names):
    """
    Raw (not imputed) training and test matrices with their columns in exactly the order of the
    saved model's feature_columns, so every SHAP value / LIME rule is matched to the right name.
    """
    columns = list(data["feature_columns"])
    missing = [name for name in feature_names if name not in columns]
    if missing:
        raise ValueError(f"The feature cache has no column(s) {missing[:5]} used by the saved model. "
                         "Re-run the training sections after feature extraction.")
    order = [columns.index(name) for name in feature_names]
    return data["train"]["X"][:, order], data["test"]["X"][:, order]


def _model_imputer(pipeline):
    """The fitted SimpleImputer inside the model's preprocessing pipeline (None for Stacking)."""
    preprocessor = pipeline.named_steps["preprocessor"]
    if isinstance(preprocessor, Pipeline) and "imputer" in preprocessor.named_steps:
        return preprocessor.named_steps["imputer"]
    return None


def write_explainability_report(output_path, feature_set, model_name, explainer_name, units, samples,
                                unavailable=None, group_table=None):
    lines = [
        "# Explainability Report (SHAP and LIME)",
        f"_Generated: {datetime.now():%Y-%m-%d %H:%M}_",
        "",
        f"- Task: binary, class 0 = CONTROL, class 1 = {POSITIVE_CLASS_DESCRIPTION} (positive class).",
        f"- Explained model: **{feature_set} + {model_name}** (best classical model by validation Macro-F1)",
        f"- SHAP explainer: {explainer_name}; plotted feature values: {units}",
        "- LIME: LimeTabularExplainer (training data as reference distribution, 3000 perturbations)",
        f"- All SHAP values and LIME weights are expressed towards **{POSITIVE_CLASS_NAME}**: positive values push the "
        "prediction towards Cognitive Impairment, negative values towards CONTROL.",
        "- Feature names: 'MFCC c3 mean' = static coefficient 3, 'MFCC delta c3 mean' = its first-order temporal "
        "derivative, 'MFCC delta-delta c3 mean' = its second-order derivative (same for PLP).",
        f"- Figures: shap_feature_importance.png, shap_group_importance.png, shap_summary_{POSITIVE_KEY}.png, "
        "shap_waterfall_<UID>.png, lime_<UID>.png, ../preprocessing/preprocessing_<UID>.png",
        "- Feature importance describes what this model relied on for its predictions; it does not show a causal "
        "or clinical relationship between a feature and a diagnosis.",
        "",
    ]
    if unavailable:
        lines += ["## Unavailable sample categories", *[f"- {item['description']}: {item['reason']}"
                                                         for item in unavailable], ""]
    if group_table is not None:
        lines += ["## SHAP importance by feature group", "",
                  "| Group | Features | Total mean abs SHAP | Mean per feature | Share of total |",
                  "| --- | --- | --- | --- | --- |",
                  *[f"| {row.group} | {row.n_features} | {row.total:.4f} | {row.mean_per_feature:.4f} | "
                    f"{100 * row.share_of_total:.1f}% |" for row in group_table.itertuples(index=False)],
                  ""]
    for sample in samples:
        probabilities = ", ".join(f"{c} {p:.3f}" for c, p in zip(CLASS_NAMES, sample["model_probabilities"]))
        lines += [
            f"## UID {sample['uid']} - {sample['role']}",
            f"- True label (shown for academic comparison only, never used as an input): {sample['true_class']}",
            f"- Predicted label: **{sample['predicted_now']}** ({probabilities})",
            f"- Prediction is {'correct' if sample['true_class'] == sample['predicted_now'] else 'incorrect'}",
            "",
            f"SHAP - features pushing towards {POSITIVE_CLASS_NAME}:",
            *[f"  - {name} = {value:.4g} (SHAP {contribution:+.4f})" for name, value, contribution in sample["shap_supporting"]],
            "",
            "SHAP - features pushing towards CONTROL:",
            *[f"  - {name} = {value:.4g} (SHAP {contribution:+.4f})" for name, value, contribution in sample["shap_opposing"]],
            "",
            f"LIME - local rules (weight > 0 towards {POSITIVE_CLASS_NAME}, < 0 towards CONTROL):",
            *[f"  - {rule}: {weight:+.4f}" for rule, weight in sample["lime"]],
            "",
        ]
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {output_path}")
