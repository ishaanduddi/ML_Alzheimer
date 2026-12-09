# evaluation.py
# Binary evaluation (0 = CONTROL, 1 = Cognitive Impairment = MCI + ADRD; the positive class is
# always Cognitive Impairment) of every configuration (3 feature sets x 9 models) from the stored
# predictions. Saves every figure as a separate 300-DPI PNG (confusion matrices, ROC curves,
# training curves and model-comparison charts in sub-folders of results/evaluation/) and writes
# results/model_results.csv and results/classification_report.md.
#
# Model selection always uses VALIDATION Macro-F1; the test-set metrics are reported for the
# selected models but never used to choose them.

from datetime import datetime

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, precision_score, recall_score, roc_auc_score,
                             roc_curve)

from models import CLASSICAL_MODELS, DEEP_MODELS, HYBRID_MODELS, MODEL_NAMES, SEQUENCE_MODELS
from utils import (AUXILIARY_FEATURE_COUNT, CLASS_COLORS, CLASS_KEYS, CLASS_NAMES, DIAGNOSIS_GROUPS,
                   FEATURE_SET_CODES, FEATURE_SET_COLORS, FEATURE_SET_LABELS, FEATURE_SETS, MODEL_INPUT_COUNTS,
                   POSITIVE_CLASS, POSITIVE_CLASS_DESCRIPTION, POSITIVE_CLASS_NAME, PROBABILITY_COLUMNS,
                   SEQUENCE_DIMS, SPECTRAL_FEATURE_COUNTS, apply_paper_style, dataframe_to_markdown,
                   figure_output_dir, file_name_part, map_diagnosis, map_diagnosis_group, save_figure,
                   split_summary)

LABELS = list(range(len(CLASS_NAMES)))      # [0, 1]
apply_paper_style()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def positive_scores(probabilities):
    """
    Score of the positive class (Cognitive Impairment). Accepts an (n, 2) probability array or an
    (n,) array that already holds the positive-class probability / score.
    """
    values = np.asarray(probabilities, dtype=float)
    if values.ndim == 2:
        totals = values.sum(axis=1)
        totals[totals <= 0] = 1.0
        return values[:, POSITIVE_CLASS] / totals
    return values.reshape(-1)


def predicted_labels(probabilities):
    """Predicted class = the class with the higher probability (same as argmax over the two columns)."""
    return (positive_scores(probabilities) > 0.5).astype(int)


def compute_metrics(y_true, probabilities):
    """
    Binary metrics with Cognitive Impairment as the positive class:
      accuracy, precision / recall (= sensitivity) / F1 of the positive class, specificity,
      macro precision / recall, Macro-F1 (selection metric), weighted F1, ROC-AUC (from the
      positive-class probability; NaN if the true labels contain only one class), balanced
      accuracy, and per-class precision / recall / F1 / support.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = positive_scores(probabilities)
    y_pred = (scores > 0.5).astype(int)
    roc_auc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) == 2 else np.nan
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=LABELS).ravel()

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "precision_macro": precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0),
        "roc_auc": roc_auc,
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    for i, key in enumerate(CLASS_KEYS):
        metrics[f"{key}_precision"] = precision[i]
        metrics[f"{key}_recall"] = recall[i]
        metrics[f"{key}_f1"] = f1[i]
        metrics[f"{key}_support"] = int(support[i])
    return metrics


def evaluate_all(predictions, training_summary, feature_sets=None):
    """One row per configuration (feature set x model) with validation and test metrics."""
    feature_sets = [fs for fs in FEATURE_SETS if fs in set(feature_sets or FEATURE_SETS)]
    predictions = predictions[predictions["feature_set"].isin(feature_sets) & predictions["model"].isin(MODEL_NAMES)]
    if predictions.empty:
        raise ValueError("No stored predictions for the requested feature sets. Run the training sections first.")
    rows = []
    for (feature_set, model_name), group in predictions.groupby(["feature_set", "model"]):
        row = {"feature_set": feature_set, "model": model_name}
        for split_name in ["val", "test"]:
            part = group[group["split_set"] == split_name]
            metrics = compute_metrics(part["true_label"], part[PROBABILITY_COLUMNS].to_numpy())
            row.update({f"{split_name}_{name}": value for name, value in metrics.items()})
        rows.append(row)
    results = pd.DataFrame(rows)
    summary_columns = [c for c in ["feature_set", "model", "model_type", "n_features", "n_auxiliary",
                                   "train_time_s", "selected_params"] if c in training_summary.columns]
    results = results.merge(training_summary[summary_columns], on=["feature_set", "model"], how="left")
    results["feature_set"] = pd.Categorical(results["feature_set"], FEATURE_SETS, ordered=True)
    results["model"] = pd.Categorical(results["model"], MODEL_NAMES, ordered=True)
    results = results.sort_values(["feature_set", "model"]).reset_index(drop=True)
    results["feature_set"] = results["feature_set"].astype(str)
    results["model"] = results["model"].astype(str)
    expected = len(feature_sets) * len(MODEL_NAMES)
    print(f"Evaluated {len(results)} of {expected} configurations "
          f"({len(feature_sets)} feature sets x {len(MODEL_NAMES)} models).")
    return results


def best_configurations(results, per_feature_set=True, top_k=1, models=None):
    """Top-k configurations by VALIDATION Macro-F1 (overall or per feature set)."""
    data = results if models is None else results[results["model"].isin(models)]
    data = data.sort_values("val_macro_f1", ascending=False)
    if per_feature_set:
        return data.groupby("feature_set", sort=False).head(top_k).reset_index(drop=True)
    return data.head(top_k).reset_index(drop=True)


def _configuration_predictions(predictions, feature_set, model_name, split_name):
    return predictions[(predictions["feature_set"] == feature_set) & (predictions["model"] == model_name)
                       & (predictions["split_set"] == split_name)]


def classification_report_table(predictions, feature_set, model_name, split_name="test"):
    """Per-class precision / recall / F1 / support plus the macro average (binary task)."""
    part = _configuration_predictions(predictions, feature_set, model_name, split_name)
    metrics = compute_metrics(part["true_label"], part[PROBABILITY_COLUMNS].to_numpy())
    rows = [{"class": name, "precision": metrics[f"{key}_precision"], "recall": metrics[f"{key}_recall"],
             "f1": metrics[f"{key}_f1"], "support": metrics[f"{key}_support"]}
            for name, key in zip(CLASS_NAMES, CLASS_KEYS)]
    rows.append({"class": "macro average", "precision": metrics["precision_macro"],
                 "recall": metrics["recall_macro"], "f1": metrics["macro_f1"],
                 "support": sum(metrics[f"{key}_support"] for key in CLASS_KEYS)})
    return pd.DataFrame(rows)


def confusion_matrix_table(predictions, feature_set, model_name, split_name="test"):
    """2 x 2 confusion matrix (rows = true class, columns = predicted class)."""
    part = _configuration_predictions(predictions, feature_set, model_name, split_name)
    matrix = confusion_matrix(part["true_label"], predicted_labels(part[PROBABILITY_COLUMNS].to_numpy()),
                              labels=LABELS)
    return pd.DataFrame(matrix, index=[f"true {c}" for c in CLASS_NAMES],
                        columns=[f"predicted {c}" for c in CLASS_NAMES])


# ---------------------------------------------------------------------------
# Comparison tables
# ---------------------------------------------------------------------------
MAIN_METRIC_COLUMNS = ["val_macro_f1", "test_accuracy", "test_precision", "test_recall", "test_f1",
                       "test_macro_f1", "test_roc_auc", "test_balanced_accuracy"]


def comparison_tables(results):
    """
    The main comparison tables (selection by VALIDATION Macro-F1, test metrics reported):
      all_configurations - all 27 configurations
      best_per_feature_set - the best model of each feature set
      overall_best - the single best configuration
    """
    columns = ["feature_set", "model"] + [c for c in ["n_features", "n_auxiliary"] if c in results.columns] \
        + MAIN_METRIC_COLUMNS
    return {
        "all_configurations": results[columns].reset_index(drop=True),
        "best_per_feature_set": best_configurations(results, per_feature_set=True, top_k=1)[columns],
        "overall_best": best_configurations(results, per_feature_set=False, top_k=1)[columns],
    }


def pca_comparison_table(pca_table, variant):
    """
    Original features vs one PCA variant ('PCA 90%' or 'PCA 95%') for every selected configuration.
    Columns: retained components, validation Macro-F1 / ROC-AUC (both variants and the difference)
    and the test Macro-F1 / ROC-AUC (reported only; never used for selection).
    """
    if pca_table is None or pca_table.empty:
        return pd.DataFrame()
    original = pca_table[pca_table["variant"] == "Original"].set_index(["feature_set", "model"])
    reduced = pca_table[pca_table["variant"] == variant].set_index(["feature_set", "model"])
    rows = []
    for key in reduced.index:
        if key not in original.index:
            continue
        o, r = original.loc[key], reduced.loc[key]
        rows.append({"feature_set": key[0], "model": key[1],
                     "original_inputs": o["n_features"], "pca_components": r["n_features"],
                     "val_macro_f1_original": o["val_macro_f1"], f"val_macro_f1_{variant}": r["val_macro_f1"],
                     "val_macro_f1_change": r["val_macro_f1"] - o["val_macro_f1"],
                     "val_roc_auc_original": o["val_roc_auc"], f"val_roc_auc_{variant}": r["val_roc_auc"],
                     "test_macro_f1_original": o["test_macro_f1"], f"test_macro_f1_{variant}": r["test_macro_f1"],
                     "test_roc_auc_original": o["test_roc_auc"], f"test_roc_auc_{variant}": r["test_roc_auc"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures - every chart is saved as its own 300-DPI PNG (suitable for a paper)
# ---------------------------------------------------------------------------
# Sub-folders of results/evaluation/
CONFUSION_MATRIX_DIR = "confusion_matrices"
ROC_CURVE_DIR = "roc_curves"
TRAINING_CURVE_DIR = "training_curves"
MODEL_COMPARISON_DIR = "model_comparisons"

COMPARISON_METRICS = [("val_macro_f1", "Validation Macro-F1 (selection metric)", "val_macro_f1"),
                      ("test_accuracy", "Test accuracy", "accuracy"),
                      ("test_macro_f1", "Test Macro-F1", "macro_f1"),
                      ("test_roc_auc", f"Test ROC-AUC ({POSITIVE_CLASS_NAME} = positive)", "roc_auc"),
                      ("test_balanced_accuracy", "Test balanced accuracy", "balanced_accuracy")]


def _configuration_name(feature_set, model_name):
    """File-name part such as 'FS_A_CNN_BiLSTM_Attention'."""
    return f"{file_name_part(FEATURE_SET_CODES[feature_set])}_{file_name_part(model_name)}"


def _configuration_title(feature_set, model_name):
    return f"{model_name} - {FEATURE_SET_CODES[feature_set]} ({feature_set})"


def plot_model_comparison(results, output_dir):
    """
    One grouped bar chart per metric (validation Macro-F1 and test accuracy, Macro-F1, ROC-AUC,
    balanced accuracy). Each chart compares the nine models (x-axis) and the three feature sets
    (coloured bars). Saved as model_comparisons/model_comparison_<metric>.png.
    """
    folder = figure_output_dir(output_dir) / MODEL_COMPARISON_DIR
    feature_sets = [fs for fs in FEATURE_SETS if fs in set(results["feature_set"])]
    x = np.arange(len(MODEL_NAMES))
    width = 0.8 / max(len(feature_sets), 1)
    saved = []
    for column, title, file_part in COMPARISON_METRICS:
        fig, ax = plt.subplots(figsize=(8.0, 3.9))
        for i, feature_set in enumerate(feature_sets):
            part = results[results["feature_set"] == feature_set].set_index("model").reindex(MODEL_NAMES)
            offset = (i - (len(feature_sets) - 1) / 2) * width
            ax.bar(x + offset, part[column], width, label=FEATURE_SET_LABELS[feature_set],
                   color=FEATURE_SET_COLORS[feature_set])
        chance = 0.5
        ax.axhline(chance, color="grey", linestyle=":", linewidth=1, label="Chance level (binary)")
        ax.set_ylim(0, 1)
        ax.set_ylabel(title)
        ax.set_title(f"{title} by model and feature set")
        ax.set_xticks(x, MODEL_NAMES, rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=1, frameon=False)
        saved.append(save_figure(fig, folder / f"model_comparison_{file_part}.png"))
    print(f"Saved {len(saved)} model-comparison charts to {folder}")
    return saved


def plot_confusion_matrices(predictions, output_dir, split_name="test", feature_sets=None, configurations=None):
    """
    One 2 x 2 confusion matrix per configuration, saved as
    confusion_matrices/confusion_matrix_<FS>_<Model>.png. Rows = true class, columns = predicted
    class (CONTROL, Cognitive Impairment). Cells show the count and the row percentage.
    configurations: optional list of (feature_set, model); default = every configuration.
    """
    folder = figure_output_dir(output_dir) / CONFUSION_MATRIX_DIR
    if configurations is None:
        feature_sets = feature_sets or FEATURE_SETS
        configurations = [(fs, m) for fs in feature_sets for m in MODEL_NAMES]
    saved, missing = [], []
    for feature_set, model_name in configurations:
        part = _configuration_predictions(predictions, feature_set, model_name, split_name)
        if part.empty:
            missing.append(f"{feature_set} + {model_name}")
            continue
        y_pred = predicted_labels(part[PROBABILITY_COLUMNS].to_numpy())
        matrix = confusion_matrix(part["true_label"], y_pred, labels=LABELS)
        row_percent = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)

        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        image = ax.imshow(row_percent, cmap="Blues", vmin=0, vmax=1)
        for i in LABELS:
            for j in LABELS:
                ax.text(j, i, f"{matrix[i, j]}\n({100 * row_percent[i, j]:.1f}%)", ha="center", va="center",
                        fontsize=10, color="white" if row_percent[i, j] > 0.6 else "black")
        tick_labels = ["CONTROL", "Cognitive\nImpairment"]
        ax.set_xticks(LABELS, tick_labels)
        ax.set_yticks(LABELS, tick_labels)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{_configuration_title(feature_set, model_name)}\n({split_name} set)", fontsize=10)
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("Row proportion", fontsize=9)
        saved.append(save_figure(fig, folder / f"confusion_matrix_{_configuration_name(feature_set, model_name)}.png"))

    print(f"Confusion matrices ({split_name} set): {len(saved)} of {len(configurations)} saved to {folder}")
    if missing:
        print("  No predictions (skipped): " + ", ".join(missing))
    return {"saved": saved, "missing": missing}


def plot_roc_curves(predictions, configurations=None, output_dir=None, split_name="test"):
    """
    ROC curve of the positive class (Cognitive Impairment) from the predicted positive-class
    probability, one image per configuration: roc_curves/roc_curve_<FS>_<Model>.png.
    configurations: list of (feature_set, model) pairs; None = every configuration with predictions.
    A curve is skipped (not drawn with an invalid AUC) when the true labels contain only one class.
    """
    if output_dir is None:
        raise ValueError("output_dir is required")
    folder = figure_output_dir(output_dir) / ROC_CURVE_DIR
    if configurations is None:
        available = set(zip(predictions["feature_set"], predictions["model"]))
        configurations = [(fs, m) for fs in FEATURE_SETS for m in MODEL_NAMES if (fs, m) in available]
    saved = []
    for feature_set, model_name in configurations:
        part = _configuration_predictions(predictions, feature_set, model_name, split_name)
        if part.empty:
            print(f"  No predictions for {feature_set} + {model_name} - ROC curve skipped")
            continue
        y_true = part["true_label"].to_numpy().astype(int)
        if len(np.unique(y_true)) < 2:
            print(f"  Only one class in the {split_name} labels of {feature_set} + {model_name} - ROC curve skipped")
            continue
        scores = positive_scores(part[PROBABILITY_COLUMNS].to_numpy())
        fpr, tpr, _ = roc_curve(y_true, scores, pos_label=POSITIVE_CLASS)
        auc_value = roc_auc_score(y_true, scores)
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        ax.plot(fpr, tpr, color=CLASS_COLORS[POSITIVE_CLASS_NAME], linewidth=1.8,
                label=f"{POSITIVE_CLASS_NAME} (AUC = {auc_value:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="Chance (AUC = 0.5)")
        ax.set_title(f"{_configuration_title(feature_set, model_name)}\nROC curve ({split_name} set)", fontsize=10)
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("True positive rate (sensitivity)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)
        saved.append(save_figure(fig, folder / f"roc_curve_{_configuration_name(feature_set, model_name)}.png"))
    print(f"Saved {len(saved)} ROC-curve images to {folder}")
    return saved


def plot_training_curves(histories, output_dir, feature_sets=None):
    """
    Training and validation loss of every sequence network (CNN-LSTM, CNN-BiLSTM-Attention and the
    BiLSTM stage of TempoBoostNet), one image per (feature set, model):
    training_curves/training_curve_<FS>_<Model>.png (dotted line = best epoch).
    """
    folder = figure_output_dir(output_dir) / TRAINING_CURVE_DIR
    feature_sets = feature_sets or FEATURE_SETS
    saved = []
    for feature_set in feature_sets:
        for model_name in SEQUENCE_MODELS:
            history = histories.get(f"{feature_set} | {model_name}")
            if history is None:
                print(f"  No training history for {feature_set} + {model_name} - skipped")
                continue
            epochs = np.arange(1, len(history["train_loss"]) + 1)
            fig, ax = plt.subplots(figsize=(5.0, 3.6))
            ax.plot(epochs, history["train_loss"], label="Training loss", color="#4C72B0", linewidth=1.6)
            ax.plot(epochs, history["val_loss"], label="Validation loss", color="#DD8452", linewidth=1.6)
            ax.axvline(history["best_epoch"], color="grey", linestyle=":", label="Best epoch (val Macro-F1)")
            suffix = " - BiLSTM stage (temporary head)" if model_name in HYBRID_MODELS else ""
            ax.set_title(_configuration_title(feature_set, model_name) + suffix, fontsize=10)
            ax.set_xlabel("Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # whole epochs only
            ax.set_ylabel("Weighted binary cross-entropy")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            saved.append(save_figure(fig, folder / f"training_curve_{_configuration_name(feature_set, model_name)}.png"))
    print(f"Saved {len(saved)} training-curve images to {folder}")
    return saved


def per_corpus_accuracy(predictions, split_table, feature_set, model_name, split_name="test"):
    """Accuracy per corpus for one configuration - a check for recording-source effects."""
    part = _configuration_predictions(predictions, feature_set, model_name, split_name).merge(
        split_table[["uid", "corpus"]], on="uid")
    part = part.assign(correct=predicted_labels(part[PROBABILITY_COLUMNS].to_numpy()) == part["true_label"])
    table = part.groupby("corpus").agg(recordings=("uid", "size"), accuracy=("correct", "mean")).reset_index()
    return table.sort_values("recordings", ascending=False)


def per_group_recall(predictions, split_table, feature_set, model_name, split_name="test"):
    """
    Descriptive: share of recordings predicted as Cognitive Impairment within each diagnostic sub-group
    (CONTROL / MCI / ADRD). Shows how well MCI, the subtler part of the positive class, is detected.
    """
    part = _configuration_predictions(predictions, feature_set, model_name, split_name).merge(
        split_table[["uid", "original_diagnosis"]], on="uid")
    part = part.assign(group=part["original_diagnosis"].apply(map_diagnosis_group),
                       predicted_positive=predicted_labels(part[PROBABILITY_COLUMNS].to_numpy()) == POSITIVE_CLASS)
    table = part.groupby("group").agg(recordings=("uid", "size"),
                                      predicted_cognitive_impairment=("predicted_positive", "mean"))
    return table.reindex(DIAGNOSIS_GROUPS).dropna(how="all").reset_index()


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def _interpretation(results, overall, pca_table=None):
    """Short, data-driven observations (every number comes from the results tables)."""
    lines = []
    feature_sets = [fs for fs in FEATURE_SETS if fs in set(results["feature_set"])]
    mean_by_set = results.groupby("feature_set")["test_macro_f1"].mean().reindex(feature_sets)
    lines.append(f"- Mean test Macro-F1 over the {results['model'].nunique()} models: " + ", ".join(
        f"{FEATURE_SET_CODES[fs]} {fs} = {value:.3f}" for fs, value in mean_by_set.items()) +
        f". On average, **{mean_by_set.idxmax()}** features gave the highest value.")
    groups = {"classical": CLASSICAL_MODELS, "deep (CNN-LSTM, CNN-BiLSTM-Attention)": DEEP_MODELS,
              "TempoBoostNet": HYBRID_MODELS}
    lines.append("- Mean test Macro-F1 by model family: " + ", ".join(
        f"{name} = {results.loc[results['model'].isin(models), 'test_macro_f1'].mean():.3f}"
        for name, models in groups.items() if results["model"].isin(models).any()) + ".")
    lines.append(f"- Mean test recall (sensitivity) for {POSITIVE_CLASS_NAME} = {results['test_recall'].mean():.3f}; "
                 f"mean specificity (CONTROL recall) = {results['test_specificity'].mean():.3f}.")
    gap = overall["val_macro_f1"] - overall["test_macro_f1"]
    lines.append(f"- The selected overall model has validation Macro-F1 {overall['val_macro_f1']:.3f} and test "
                 f"Macro-F1 {overall['test_macro_f1']:.3f} (difference {gap:+.3f}); a large positive difference "
                 "would indicate that validation-based selection was optimistic.")
    if pca_table is not None and not pca_table.empty:
        for variant in [v for v in pca_table["variant"].unique() if v != "Original"]:
            table = pca_comparison_table(pca_table, variant)
            if table.empty:
                continue
            better = int((table["val_macro_f1_change"] > 0).sum())
            lines.append(f"- {variant}: validation Macro-F1 was higher than with the original features in {better} of "
                         f"{len(table)} selected configurations (mean change {table['val_macro_f1_change'].mean():+.3f}). "
                         "PCA is not claimed to help unless this number supports it.")
    lines.append("- Accuracy is influenced by the class imbalance (CONTROL is the majority class), so Macro-F1, "
                 "balanced accuracy and ROC-AUC are the more informative metrics for comparing models.")
    return lines


def _feature_extraction_lines(extraction_report):
    counts = extraction_report.get("feature_counts", {})

    def count(group, default):
        return counts.get(group, default)

    width = extraction_report.get("delta_width", 9)
    lines = [
        f"- **MFCC**: 13 coefficients (16 kHz, FFT 512, 25 ms Hann window, 10 ms hop, 40 Mel bands); mean and std "
        f"of the static ({count('mfcc', 26)}), delta ({count('mfcc_delta', 26)}) and delta-delta "
        f"({count('mfcc_delta2', 26)}) coefficients = 78 features.",
        f"- **PLP**: 13 cepstral coefficients (Bark filterbank, equal-loudness pre-emphasis, cube-root compression, "
        f"LPC order 12); static ({count('plp', 26)}), delta ({count('plp_delta', 26)}) and delta-delta "
        f"({count('plp_delta2', 26)}) statistics = 78 features.",
        f"- Delta / delta-delta: librosa.feature.delta over the frame-level coefficients ({width}-frame window), "
        "computed inside speech runs; only speech frames enter the mean / std.",
        f"- **Auxiliary features ({AUXILIARY_FEATURE_COUNT})**: prosodic {count('prosodic', 17)} (pitch, energy, pauses, "
        f"durations, speaking / articulation rate), voice quality {count('voice_quality', 5)} (jitter, shimmer, HNR) "
        "and 2 demographics (age, gender).",
        "",
        "| Code | Feature set | Acoustic (static + delta + delta-delta) | Auxiliary | Classical-model inputs | "
        "Sequence channels per frame (deep models + 24 auxiliary) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for fs in FEATURE_SETS:
        lines.append(f"| {FEATURE_SET_CODES[fs]} | {fs} | {SPECTRAL_FEATURE_COUNTS[fs]} | {AUXILIARY_FEATURE_COUNT} | "
                     f"{MODEL_INPUT_COUNTS[fs]} | {SEQUENCE_DIMS[fs]} |")
    lines += ["", f"- Failed audio extractions: {extraction_report.get('failed_extractions', 0)}."]
    return lines


CLASS_WEIGHTING_LINES = [
    "| Model | Existing imbalance mechanism (weights from the training labels only) |",
    "| --- | --- |",
    "| XGBoost | balanced `sample_weight` (compute_sample_weight) |",
    "| SVM (RBF), Logistic Regression, Decision Tree | `class_weight=\"balanced\"` |",
    "| Random Forest | `class_weight=\"balanced_subsample\"` |",
    "| Stacking | base models / meta-classifier keep their own class_weight (the XGBoost base model is unweighted) |",
    "| CNN-LSTM, CNN-BiLSTM-Attention | class-weighted binary cross-entropy (compute_class_weight) |",
    "| TempoBoostNet | BiLSTM stage: the same class-weighted loss; XGBoost stage: balanced `sample_weight` |",
    "",
    "No oversampling or synthetic data is used, and the validation and test sets keep their natural distribution.",
]

TEMPOBOOSTNET_LINES = [
    "- **From the reference paper** (Kuppusamy & Rajesh, Egyptian Informatics Journal 34 (2026) 100978, Sections 3.3.5, "
    "3.4, Table 3): standardised frame-level features (25 ms / 10 ms) -> 2-layer BiLSTM (128 units per direction) -> "
    "hidden states **summed over time** (256-d) -> XGBoost (500 trees, depth 6, subsample 0.8, learning rate 0.05); "
    "dropout 0.6, L2 kernel regularisation 0.02, Dense(32, swish), Adam (0.001), gradient clipping 1.0, batch 32, "
    "100 epochs.",
    "- **Project adaptations**: input = 39 / 39 / 78 MFCC / PLP channels (no chroma, spectral contrast, log-Mel or "
    "Wav2Vec 2.0); the 24 auxiliary features pass through a small dense branch (16 swish units) and are fused with the "
    "temporal representation; the BiLSTM is first trained with a temporary head (Dense(32, swish) + auxiliary branch -> "
    "one logit, class-weighted loss); the output layer is then removed and XGBoost is fitted on the TRAINING "
    "representations (256-d sum + 16-d auxiliary); recurrent dropout 0.3 is applied as inter-layer dropout because "
    "cuDNN LSTMs do not support recurrent dropout (not equivalent); best epoch by validation Macro-F1 with early "
    "stopping. This is an adaptation, not an exact reproduction of the paper.",
]


def write_classification_report(paths, results, predictions, split_table, extraction_report,
                                ablation=None, pca_table=None):
    tables = comparison_tables(results)
    overall = best_configurations(results, per_feature_set=False, top_k=1).iloc[0]

    original = split_table["original_diagnosis"].value_counts().rename_axis("original_diagnosis").reset_index(
        name="recordings")
    original["diagnostic_group"] = original["original_diagnosis"].apply(map_diagnosis_group)
    original["binary_class"] = original["original_diagnosis"].apply(map_diagnosis)
    final = split_table["final_diagnosis"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    final_table = pd.DataFrame({"class_id": LABELS, "class": CLASS_NAMES, "recordings": final.values,
                                "percent": (100 * final.values / final.sum()).round(1)})
    per_class_columns = ["feature_set", "model"] + [f"test_{k}_{m}" for k in CLASS_KEYS
                                                    for m in ["precision", "recall", "f1"]]

    lines = [
        "# Classification Report - Speech-based Detection of Cognitive Impairment",
        f"_Generated automatically on {datetime.now():%Y-%m-%d %H:%M} from the notebook results._",
        "",
        "> Academic research prototype - not a clinical diagnostic tool.",
        "",
        "## 1. Dataset and binary task",
        "### Original diagnosis labels (recordings used)",
        dataframe_to_markdown(original),
        "",
        "### Binary class definition",
        f"- Class 0: **CONTROL**; class 1 (positive class): **{POSITIVE_CLASS_DESCRIPTION}** = MCI + ProbableAD + AD + "
        "PPA. The positive class is not called AD/ADRD because it also contains MCI.",
        "",
        dataframe_to_markdown(final_table, "{:.1f}"),
        "",
        "### Train / validation / test split",
        "The official test set is kept as the held-out test set; a validation subset (about 15 %) is taken from the "
        "official training set, stratified by diagnostic sub-group (CONTROL / MCI / ADRD, which also stratifies the "
        "binary label) and grouped by UID (random_state = 42). The partitions are the same as in the earlier "
        "three-class version. Each UID appears in exactly one partition.",
        "",
        dataframe_to_markdown(split_summary(split_table)),
        "",
        "## 2. Feature extraction",
        *_feature_extraction_lines(extraction_report),
        "",
        "## 3. Class weighting",
        *CLASS_WEIGHTING_LINES,
        "",
        "## 4. TempoBoostNet",
        *TEMPOBOOSTNET_LINES,
        "",
        f"## 5. All {len(results)} configurations (validation Macro-F1 for selection, test metrics reported)",
        f"Precision, recall and F1 refer to the positive class ({POSITIVE_CLASS_NAME}); ROC-AUC uses the positive-class "
        "probability. `n_features` = classical-model inputs, or frame channels for the sequence models (which also "
        "receive `n_auxiliary` = 24 auxiliary features). Classical models had a small hyperparameter search on the "
        "validation set and the networks used validation-based epoch selection, so validation scores are slightly "
        "optimistic; the untouched test set gives the unbiased estimate.",
        "",
        dataframe_to_markdown(tables["all_configurations"]),
        "",
        "### Hyperparameters selected on the validation set",
        dataframe_to_markdown(results[["feature_set", "model", "selected_params"]])
        if "selected_params" in results.columns else "_Not recorded._",
        "",
        "## 6. Per-class precision, recall and F1 (test set)",
        dataframe_to_markdown(results[per_class_columns]),
        "",
        "## 7. Best model per feature set (selected by validation Macro-F1)",
        dataframe_to_markdown(tables["best_per_feature_set"]),
        "",
        "## 8. Overall best model (selected by validation Macro-F1)",
        f"**{overall['feature_set']} + {overall['model']}** (validation Macro-F1 {overall['val_macro_f1']:.4f}). "
        f"Test results: accuracy {overall['test_accuracy']:.4f}, precision {overall['test_precision']:.4f}, "
        f"recall {overall['test_recall']:.4f}, F1 {overall['test_f1']:.4f}, Macro-F1 {overall['test_macro_f1']:.4f}, "
        f"ROC-AUC {overall['test_roc_auc']:.4f}, balanced accuracy {overall['test_balanced_accuracy']:.4f}.",
        "",
        "Confusion matrix (test set):",
        "",
        dataframe_to_markdown(confusion_matrix_table(predictions, overall["feature_set"], overall["model"])
                              .reset_index().rename(columns={"index": ""})),
        "",
        "Classification report (test set):",
        "",
        dataframe_to_markdown(classification_report_table(predictions, overall["feature_set"], overall["model"])),
        "",
        "Share predicted as Cognitive Impairment per diagnostic sub-group (descriptive, test set):",
        "",
        dataframe_to_markdown(per_group_recall(predictions, split_table, overall["feature_set"], overall["model"])),
        "",
        "### Accuracy per corpus (overall best model, test set)",
        "Corpus is not a model input, but recording conditions differ between corpora and some corpora contain "
        "only one class, so this table helps to spot recording-source effects.",
        "",
        dataframe_to_markdown(per_corpus_accuracy(predictions, split_table, overall["feature_set"], overall["model"])),
        "",
    ]
    if pca_table is not None and not pca_table.empty:
        lines += ["## 9. PCA model-performance experiments",
                  "Top two models per feature set by validation Macro-F1, retrained with PCA keeping 90 % and 95 % of "
                  "the variance (scaler and PCA fitted on the training partition only; frame-level PCA of the acoustic "
                  "channels for sequence models). Test values are reported for comparison only.", ""]
        for variant in ["PCA 90%", "PCA 95%"]:
            table = pca_comparison_table(pca_table, variant)
            if not table.empty:
                lines += [f"### Original features vs {variant}", dataframe_to_markdown(table), ""]
    if ablation is not None and not ablation.empty:
        lines += ["## 10. Language ablation (optional experiment)",
                  "Language one-hot inputs added to the best classical model of each feature set.", "",
                  dataframe_to_markdown(ablation), ""]
    lines += ["## Comparison and interpretation", *_interpretation(results, overall, pca_table), ""]

    paths.classification_report_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {paths.classification_report_md}")


def save_model_results(results, paths):
    results.to_csv(paths.model_results_csv, index=False)
    print(f"Saved {paths.model_results_csv}")
