# feature_analysis.py
# Feature-level analysis for the binary task (CONTROL vs Cognitive Impairment) and the three
# feature sets (FS-A MFCC, FS-B PLP, FS-C MFCC+PLP; static + delta + delta-delta + 24 auxiliary):
#   1. Pearson correlation heatmaps (MFCC block, PLP block, all features) and highly correlated pairs
#   2. Class-wise comparisons: auxiliary-feature box plots, standardised mean differences
#      (Cohen's d) per feature and per feature group
#   3. PCA (Stage A): explained / cumulative variance, components for 90 % and 95 %, 2-D scatter plots
#   4. LDA class separability: binary task -> at most C - 1 = 1 discriminant component, so a
#      one-dimensional projection and class-density plot are produced (no fabricated LD2)
#   5. PCA model-performance experiments (Stage B): top-2 models per feature set (validation
#      Macro-F1) retrained with PCA keeping 90 % and 95 % of the variance
# Imputers, scalers, PCA and LDA are always fitted on the TRAINING partition only and then used to
# transform / project the validation (and, in Stage B, test) data. No K-Means, t-SNE or UMAP.

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluation import best_configurations, compute_metrics
from feature_extraction import feature_columns_by_group, load_feature_set
from models import model_type
from training import build_tabular_dataset, load_sequence_dataset, predictions_to_frame, run_experiment
from utils import (CLASS_COLORS, CLASS_NAMES, FEATURE_SET_CODES, FEATURE_SET_COLORS, FEATURE_SET_LABELS,
                   FEATURE_SETS, POSITIVE_CLASS, PROBABILITY_COLUMNS, RANDOM_STATE, apply_paper_style,
                   dataframe_to_markdown,
                   feature_display_name, feature_group_name, figure_output_dir, file_name_part, save_figure)

VARIANCE_LEVELS = [0.90, 0.95]          # PCA variance thresholds (Stage A and Stage B)

# Sub-folders of results/feature_analysis/ (one PNG per chart, 300 DPI)
CORRELATION_DIR = "correlation"
CLASS_COMPARISON_DIR = "class_comparison"
PCA_DIR = "pca"
LDA_DIR = "lda"
PCA_EXPERIMENT_DIR = "pca_experiments"

apply_paper_style()


def _code(feature_set):
    return file_name_part(FEATURE_SET_CODES[feature_set])


def _imputer_scaler():
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])


def _scaled_inputs(paths, split_table, feature_set):
    """Classical-model inputs (acoustic + 24 auxiliary), imputed and scaled with TRAINING statistics."""
    data = build_tabular_dataset(load_feature_set(paths, feature_set), split_table)
    prep = _imputer_scaler().fit(data["train"]["X"])
    return data, prep.transform(data["train"]["X"]), prep.transform(data["val"]["X"])


# ---------------------------------------------------------------------------
# 1. Correlation analysis
# ---------------------------------------------------------------------------
def highly_correlated_pairs(correlation, threshold=0.9):
    """Feature pairs with |r| >= threshold, strongest first (upper triangle only)."""
    columns = ["feature_1", "feature_2", "correlation"]
    if correlation.empty:
        return pd.DataFrame(columns=columns)
    upper = correlation.where(np.triu(np.ones(correlation.shape, dtype=bool), k=1))
    pairs = upper.stack().reset_index()
    pairs.columns = columns
    pairs = pairs[pairs["correlation"].abs() >= threshold]
    return pairs.reindex(pairs["correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def _mark_groups(ax, group_sizes, label_groups):
    """Draw lines between feature groups; optionally write the group names on the axes."""
    edges = np.cumsum([0] + [size for _, size in group_sizes])
    for edge in edges[1:-1]:
        ax.axhline(edge, color="black", linewidth=0.8)
        ax.axvline(edge, color="black", linewidth=0.8)
    if label_groups:
        centres = [(edges[i] + edges[i + 1]) / 2 for i in range(len(group_sizes))]
        names = [name for name, _ in group_sizes]
        ax.set_xticks(centres, names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(centres, names, rotation=0, fontsize=8)


def plot_correlation_heatmaps(paths, split_table, output_dir, feature_set="MFCC+PLP", method="pearson",
                              threshold=0.9):
    """
    Correlation of the cached features of one feature set (default FS-C, which contains all MFCC and
    PLP features) on the TRAINING partition only. One PNG per block in correlation/:
      correlation_mfcc.png     - 78 MFCC statistics (static | delta | delta-delta)
      correlation_plp.png      - 78 PLP statistics (static | delta | delta-delta)
      correlation_combined.png - all features incl. prosodic and voice quality (groups marked)
    Black lines separate the static, delta and delta-delta blocks. Returns {"mfcc", "plp", "combined"}:
    tables of feature pairs with |r| >= threshold.
    """
    folder = figure_output_dir(output_dir) / CORRELATION_DIR
    features = load_feature_set(paths, feature_set)
    train_uids = split_table.loc[split_table["split_set"] == "train", "uid"]
    frame = features[features["uid"].isin(train_uids)].drop(columns="uid")
    groups = feature_columns_by_group(frame.columns)
    group_labels = {"mfcc": "MFCC static", "mfcc_delta": "MFCC delta", "mfcc_delta2": "MFCC delta-delta",
                    "plp": "PLP static", "plp_delta": "PLP delta", "plp_delta2": "PLP delta-delta",
                    "prosodic": "Prosodic", "voice_quality": "Voice quality"}
    blocks = {"mfcc": ["mfcc", "mfcc_delta", "mfcc_delta2"],
              "plp": ["plp", "plp_delta", "plp_delta2"],
              "combined": list(group_labels)}

    summary = {}
    for name, block_groups in blocks.items():
        block_groups = [g for g in block_groups if groups[g]]
        columns = [c for g in block_groups for c in groups[g]]
        if not columns:
            summary[name] = highly_correlated_pairs(pd.DataFrame(), threshold)
            print(f"{name}: no features in {feature_set} - skipped")
            continue
        correlation = frame[columns].corr(method=method)
        group_sizes = [(group_labels[g], len(groups[g])) for g in block_groups]
        label_each_feature = name != "combined"
        size = max(8.0, 0.2 * len(columns)) if label_each_feature else 12.0
        fig, ax = plt.subplots(figsize=(size, size * 0.88))
        labels = [feature_display_name(c) for c in columns] if label_each_feature else False
        sns.heatmap(correlation, cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax,
                    xticklabels=labels, yticklabels=labels, cbar_kws={"shrink": 0.6, "label": f"{method} r"})
        if label_each_feature:
            ax.tick_params(labelsize=6)
        _mark_groups(ax, group_sizes, label_groups=not label_each_feature)
        ax.set_title(f"{method.capitalize()} correlation - {name.upper()} features "
                     f"({FEATURE_SET_CODES[feature_set]}, training data)", fontsize=12)
        save_figure(fig, folder / f"correlation_{name}.png")
        pairs = highly_correlated_pairs(correlation, threshold)
        pairs["feature_1"] = pairs["feature_1"].map(feature_display_name)
        pairs["feature_2"] = pairs["feature_2"].map(feature_display_name)
        summary[name] = pairs
        print(f"{name}: {len(columns)} features, {len(pairs)} pairs with |r| >= {threshold}")
    return summary


# ---------------------------------------------------------------------------
# 2. Class-wise comparisons (training data only)
# ---------------------------------------------------------------------------
def class_effect_sizes(paths, split_table, feature_set="MFCC+PLP"):
    """
    Standardised mean difference (Cohen's d, Cognitive Impairment minus CONTROL, pooled SD) of every
    classical-model input on the TRAINING partition (median-imputed). A univariate description of
    class differences - not a model-based importance and not evidence of a causal relationship.
    """
    data = build_tabular_dataset(load_feature_set(paths, feature_set), split_table)
    X = SimpleImputer(strategy="median").fit_transform(data["train"]["X"])
    y = data["train"]["y"]
    positive, negative = X[y == POSITIVE_CLASS], X[y != POSITIVE_CLASS]
    pooled = np.sqrt(((len(positive) - 1) * positive.var(axis=0, ddof=1) +
                      (len(negative) - 1) * negative.var(axis=0, ddof=1)) / (len(X) - 2))
    d = (positive.mean(axis=0) - negative.mean(axis=0)) / np.where(pooled > 0, pooled, np.nan)
    table = pd.DataFrame({"feature": data["feature_columns"],
                          "display_name": [feature_display_name(c) for c in data["feature_columns"]],
                          "group": [feature_group_name(c) for c in data["feature_columns"]],
                          "mean_CONTROL": negative.mean(axis=0), "mean_COGNITIVE_IMPAIRMENT": positive.mean(axis=0),
                          "cohens_d": d})
    table["abs_d"] = table["cohens_d"].abs()
    return table.sort_values("abs_d", ascending=False).reset_index(drop=True)


def plot_class_comparisons(paths, split_table, output_dir, feature_set="MFCC+PLP", top_n=20):
    """
    Three figures in class_comparison/ (training data only):
      effect_size_top_features.png - the top_n features by |Cohen's d|
      effect_size_by_group.png     - mean |d| per feature group (MFCC / PLP static, delta,
                                     delta-delta, prosodic, voice quality, demographics)
      auxiliary_feature_boxplots.png - distributions of the prosodic, voice-quality features and
                                     age by class (gender is binary and is summarised in the table)
    Returns {"effect_sizes": table, "group_summary": table}.
    """
    folder = figure_output_dir(output_dir) / CLASS_COMPARISON_DIR
    effects = class_effect_sizes(paths, split_table, feature_set)

    top = effects.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.0, 0.32 * len(top) + 1.4))
    colors = [CLASS_COLORS[CLASS_NAMES[POSITIVE_CLASS]] if d > 0 else CLASS_COLORS["CONTROL"] for d in top["cohens_d"]]
    ax.barh(top["display_name"], top["cohens_d"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Cohen's d (Cognitive Impairment - CONTROL)")
    ax.set_title(f"Top {len(top)} class differences ({FEATURE_SET_CODES[feature_set]}, training data)")
    ax.grid(axis="x", alpha=0.3)
    save_figure(fig, folder / "effect_size_top_features.png")

    group_summary = effects.groupby("group").agg(features=("feature", "size"), mean_abs_d=("abs_d", "mean"),
                                                 max_abs_d=("abs_d", "max")).sort_values("mean_abs_d")
    fig, ax = plt.subplots(figsize=(6.0, 0.45 * len(group_summary) + 1.2))
    ax.barh(group_summary.index, group_summary["mean_abs_d"], color="#4C72B0")
    ax.set_xlabel("Mean |Cohen's d| of the group's features")
    ax.set_title("Class differences by feature group (training data)")
    ax.grid(axis="x", alpha=0.3)
    save_figure(fig, folder / "effect_size_by_group.png")

    data = build_tabular_dataset(load_feature_set(paths, feature_set), split_table)
    columns = [c for c in data["feature_columns"] if c.startswith(("pros_", "vq_")) or c == "demo_age"]
    X = pd.DataFrame(data["train"]["X"], columns=data["feature_columns"])[columns]
    y = data["train"]["y"]
    n_cols = 6
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.3 * n_cols, 2.2 * n_rows))
    for ax, column in zip(axes.ravel(), columns):
        values = [X.loc[y == class_id, column].dropna().to_numpy() for class_id in range(len(CLASS_NAMES))]
        box = ax.boxplot(values, patch_artist=True, widths=0.6, showfliers=False)
        for patch, class_name in zip(box["boxes"], CLASS_NAMES):
            patch.set_facecolor(CLASS_COLORS[class_name])
            patch.set_alpha(0.7)
        ax.set_xticks([1, 2], ["CTRL", "CI"], fontsize=7)
        ax.set_title(column.replace("pros_", "").replace("vq_", "").replace("demo_", ""), fontsize=7)
        ax.tick_params(axis="y", labelsize=6)
    for ax in axes.ravel()[len(columns):]:
        ax.axis("off")
    fig.suptitle("Auxiliary features by class (training data; CTRL = CONTROL, CI = Cognitive Impairment)", fontsize=10)
    fig.tight_layout()
    save_figure(fig, folder / "auxiliary_feature_boxplots.png")
    print(f"Saved class-comparison figures to {folder}")
    return {"effect_sizes": effects, "group_summary": group_summary.iloc[::-1].reset_index()}


# ---------------------------------------------------------------------------
# 3. PCA (Stage A) and 4. LDA class separability
# ---------------------------------------------------------------------------
def _save_scatter(points, labels, title, x_label, y_label, output_path):
    """2-D PCA scatter plot coloured by class, saved as its own PNG."""
    fig, ax = plt.subplots(figsize=(5.0, 4.3))
    for class_id, class_name in enumerate(CLASS_NAMES):
        selected = labels == class_id
        ax.scatter(points[selected, 0], points[selected, 1], s=10, alpha=0.55,
                   color=CLASS_COLORS[class_name], label=class_name, edgecolors="none")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)
    ax.legend(title="Class", markerscale=2)
    return save_figure(fig, output_path)


def _plot_cumulative_variance(pca, feature_set, output_path):
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    components = np.arange(1, len(cumulative) + 1)
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.bar(components, pca.explained_variance_ratio_, color=FEATURE_SET_COLORS[feature_set], alpha=0.45,
           label="Explained variance per component")
    ax.plot(components, cumulative, color=FEATURE_SET_COLORS[feature_set], linewidth=1.8,
            label="Cumulative explained variance")
    for level, style in zip(VARIANCE_LEVELS, [":", "--"]):
        n = int(np.searchsorted(cumulative, level) + 1)
        ax.axhline(level, color="grey", linestyle=style, linewidth=1)
        ax.axvline(n, color="grey", linestyle=style, linewidth=1)
        ax.annotate(f"{int(level * 100)} %: {n} components", (n, level), xytext=(5, -14),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Explained variance ratio")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"PCA explained variance - {FEATURE_SET_LABELS[feature_set]}\n(fitted on training data)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    return save_figure(fig, output_path)


def _separability(scores, y):
    """Numerical separability of a one-dimensional projection (binary labels)."""
    s0, s1 = scores[y != POSITIVE_CLASS], scores[y == POSITIVE_CLASS]
    pooled = np.sqrt(((len(s0) - 1) * s0.var(ddof=1) + (len(s1) - 1) * s1.var(ddof=1)) / (len(scores) - 2))
    return {"fisher_ratio": (s1.mean() - s0.mean()) ** 2 / (s1.var(ddof=1) + s0.var(ddof=1)),
            "cohens_d": (s1.mean() - s0.mean()) / pooled if pooled > 0 else np.nan,
            "roc_auc": roc_auc_score(y, scores) if len(np.unique(y)) == 2 else np.nan}


def _plot_lda_projection(train_scores, y_train, val_scores, y_val, feature_set, folder):
    """
    Two figures per feature set:
      lda_<FS>_projection.png - one-dimensional LD1 projection of the validation samples (jittered strip plot)
      lda_<FS>_density.png    - LD1 class densities: training (dashed, LDA fitted) and validation (solid, projected)
    """
    code, saved = _code(feature_set), []
    rng = np.random.default_rng(RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    for class_id, class_name in enumerate(CLASS_NAMES):
        values = val_scores[y_val == class_id]
        ax.scatter(values, class_id + rng.uniform(-0.18, 0.18, len(values)), s=10, alpha=0.6,
                   color=CLASS_COLORS[class_name], label=class_name, edgecolors="none")
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("LD1 score (the only discriminant axis for two classes)")
    ax.set_title(f"LDA projection - {FEATURE_SET_CODES[feature_set]} ({feature_set}), validation samples "
                 "(LDA fitted on training)", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    saved.append(save_figure(fig, folder / f"lda_{code}_projection.png"))

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for class_id, class_name in enumerate(CLASS_NAMES):
        sns.kdeplot(train_scores[y_train == class_id], ax=ax, color=CLASS_COLORS[class_name], linestyle="--",
                    linewidth=1.2, label=f"{class_name} (training)")
        sns.kdeplot(val_scores[y_val == class_id], ax=ax, color=CLASS_COLORS[class_name], linewidth=1.8,
                    fill=True, alpha=0.15, label=f"{class_name} (validation)")
    ax.set_xlabel("LD1 score")
    ax.set_ylabel("Density")
    ax.set_title(f"LDA class separation - {FEATURE_SET_CODES[feature_set]} ({feature_set})", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    saved.append(save_figure(fig, folder / f"lda_{code}_density.png"))
    return saved


def run_pca_lda_analysis(paths, split_table, output_dir):
    """
    For each feature set (classical-model inputs: acoustic + 24 auxiliary, imputed and standardised
    with TRAINING statistics):
      PCA (Stage A): fitted on training data -> pca/pca_<FS>_explained_variance.png (per-component and
        cumulative variance with the 90 % / 95 % thresholds), pca/pca_<FS>_train.png and
        pca/pca_<FS>_validation.png (2-D scatter, validation projected with the training PCA).
      LDA: fitted on training data. Two classes allow only ONE discriminant component (C - 1 = 1), so
        lda/lda_<FS>_projection.png (1-D projection) and lda/lda_<FS>_density.png (class densities) are
        produced; separability is measured on the projected validation data.
    The test set is not used. Returns {"pca_components": table, "lda_scores": table}.
    """
    folder = figure_output_dir(output_dir)
    components_rows, lda_rows = [], []
    for feature_set in FEATURE_SETS:
        data, X_train, X_val = _scaled_inputs(paths, split_table, feature_set)
        y_train, y_val = data["train"]["y"], data["val"]["y"]
        code = _code(feature_set)

        pca = PCA(random_state=RANDOM_STATE).fit(X_train)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        row = {"feature_set": feature_set, "code": FEATURE_SET_CODES[feature_set], "inputs": X_train.shape[1],
               "PC1 variance": pca.explained_variance_ratio_[0], "PC1+PC2 variance": cumulative[1]}
        for level in VARIANCE_LEVELS:
            row[f"components_{int(level * 100)}%"] = int(np.searchsorted(cumulative, level) + 1)
        components_rows.append(row)
        _plot_cumulative_variance(pca, feature_set, folder / PCA_DIR / f"pca_{code}_explained_variance.png")
        ratio = pca.explained_variance_ratio_
        axis_labels = (f"PC1 ({100 * ratio[0]:.1f}% variance)", f"PC2 ({100 * ratio[1]:.1f}% variance)")
        _save_scatter(pca.transform(X_train)[:, :2], y_train,
                      f"PCA - {FEATURE_SET_CODES[feature_set]} ({feature_set}) - training samples (PCA fitted)",
                      *axis_labels, folder / PCA_DIR / f"pca_{code}_train.png")
        _save_scatter(pca.transform(X_val)[:, :2], y_val,
                      f"PCA - {FEATURE_SET_CODES[feature_set]} ({feature_set}) - validation samples (projected)",
                      *axis_labels, folder / PCA_DIR / f"pca_{code}_validation.png")

        lda = LinearDiscriminantAnalysis(n_components=1).fit(X_train, y_train)
        train_scores, val_scores = lda.transform(X_train)[:, 0], lda.transform(X_val)[:, 0]
        # Orientation fixed with TRAINING data only: larger LD1 = more like Cognitive Impairment.
        if train_scores[y_train == POSITIVE_CLASS].mean() < train_scores[y_train != POSITIVE_CLASS].mean():
            train_scores, val_scores = -train_scores, -val_scores
        _plot_lda_projection(train_scores, y_train, val_scores, y_val, feature_set, folder / LDA_DIR)
        val_pred = lda.predict(X_val)
        separation = _separability(val_scores, y_val)
        lda_rows.append({"feature_set": feature_set, "code": FEATURE_SET_CODES[feature_set],
                         "LDA components": 1,
                         "LDA train accuracy": accuracy_score(y_train, lda.predict(X_train)),
                         "LDA validation accuracy": accuracy_score(y_val, val_pred),
                         "LDA validation Macro-F1": f1_score(y_val, val_pred, average="macro"),
                         "validation LD1 ROC-AUC": separation["roc_auc"],
                         "validation Fisher ratio": separation["fisher_ratio"],
                         "validation Cohen's d": separation["cohens_d"]})
    print(f"Saved PCA images to {folder / PCA_DIR} and LDA images to {folder / LDA_DIR}")
    return {"pca_components": pd.DataFrame(components_rows), "lda_scores": pd.DataFrame(lda_rows)}


def write_feature_analysis_report(output_path, extraction_report, correlation_summary, separability,
                                  class_comparison=None):
    combined_pairs = correlation_summary["combined"]
    pca_table = separability["pca_components"]
    lda_table = separability["lda_scores"]
    best_lda = lda_table.sort_values("LDA validation Macro-F1", ascending=False).iloc[0]

    lines = [
        "# Feature Analysis (binary task: CONTROL vs Cognitive Impairment)",
        f"_Generated: {datetime.now():%Y-%m-%d %H:%M}_",
        "",
        "## Feature counts",
        f"- Feature groups: {extraction_report['feature_counts']}",
        f"- Cached features per set (acoustic + prosodic + voice quality): {extraction_report['total_features_per_set']}; "
        "age and gender are added for the models (24 auxiliary features in total).",
        f"- Missing values per set (before median imputation): {extraction_report['missing_values_per_set']}",
        f"- Failed audio extractions: {extraction_report['failed_extractions']}",
        "",
        "## Correlation analysis (Pearson, training data, FS-C)",
        f"- Pairs with |r| >= 0.9: MFCC block = {len(correlation_summary['mfcc'])}, PLP block = "
        f"{len(correlation_summary['plp'])}, all features = {len(combined_pairs)}.",
        "- Highly correlated pairs carry largely the same information (redundancy). MFCC and PLP both describe the "
        "spectral envelope, so cross-correlation between the two groups is expected; delta and delta-delta "
        "statistics are usually much less correlated with the static statistics.",
        "",
        "Top correlated pairs (all features):",
        "",
        dataframe_to_markdown(combined_pairs.head(15)) if len(combined_pairs) else "_No pair reached the threshold._",
        "",
    ]
    if class_comparison is not None:
        effects = class_comparison["effect_sizes"]
        lines += [
            "## Class-wise comparison (training data)",
            "Cohen's d = standardised mean difference (Cognitive Impairment - CONTROL). |d| around 0.2 is small, "
            "0.5 medium and 0.8 large. This is a univariate description, not a causal or clinical finding.",
            "",
            dataframe_to_markdown(effects.head(15)[["display_name", "group", "cohens_d"]]),
            "",
            "Mean |d| per feature group:",
            "",
            dataframe_to_markdown(class_comparison["group_summary"]),
            "",
        ]
    lines += [
        "## PCA (Stage A, fitted on training data)",
        dataframe_to_markdown(pca_table),
        "",
        "## LDA class separability (fitted on training data, validation data projected)",
        "With two classes LDA has exactly one discriminant component (C - 1 = 1); there is no LD2. The 2-D plots "
        "in this analysis are PCA plots.",
        "",
        dataframe_to_markdown(lda_table),
        "",
        "## Observations",
        f"- The first two principal components explain between {pca_table['PC1+PC2 variance'].min():.1%} and "
        f"{pca_table['PC1+PC2 variance'].max():.1%} of the variance, so a 2-D PCA plot shows only part of the "
        "information; overlapping classes in the PCA plot do not mean the classes are inseparable.",
        "- PCA is unsupervised (it ignores the labels); LDA uses the labels to find the single direction that best "
        "separates CONTROL from Cognitive Impairment.",
        f"- The best linear separability on validation data was obtained with **{best_lda['feature_set']}** "
        f"(LDA validation Macro-F1 = {best_lda['LDA validation Macro-F1']:.3f}, LD1 ROC-AUC = "
        f"{best_lda['validation LD1 ROC-AUC']:.3f}). A large gap between LDA training and validation accuracy "
        "indicates over-fitting of the linear projection.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {output_path}")


# ---------------------------------------------------------------------------
# 5. PCA model-performance experiments (Stage B)
# ---------------------------------------------------------------------------
def _metric_row(feature_set, model_name, variant, n_features, train_time, val_y, val_proba, test_y, test_proba,
                pca_variance=None):
    val = compute_metrics(val_y, val_proba)
    test = compute_metrics(test_y, test_proba)
    return {"feature_set": feature_set, "model": model_name, "variant": variant, "pca_variance": pca_variance,
            "n_features": n_features, "train_time_s": train_time,
            "val_macro_f1": val["macro_f1"], "val_accuracy": val["accuracy"], "val_roc_auc": val["roc_auc"],
            "test_accuracy": test["accuracy"], "test_precision": test["precision"], "test_recall": test["recall"],
            "test_f1": test["f1"], "test_macro_f1": test["macro_f1"], "test_roc_auc": test["roc_auc"]}


def run_pca_experiments(paths, split_table, results, device, top_k=2, levels=None):
    """
    Stage B. For each feature set the top-k models are chosen by VALIDATION Macro-F1 only (from the
    27-configuration results) and retrained with PCA keeping 90 % and 95 % of the variance
    (3 feature sets x 2 models x 2 thresholds = 12 PCA configurations). The scaler and PCA are fitted
    on the TRAINING partition inside the training functions and the same fitted transform is applied to
    validation and test data. Classical models: PCA on all inputs (acoustic + auxiliary); sequence models:
    frame-level PCA of the acoustic channels (the 24 auxiliary features keep their own branch).
    The 'Original' rows reuse the main results. Test metrics are stored for the final report only.
    """
    levels = levels or VARIANCE_LEVELS
    selected = best_configurations(results, per_feature_set=True, top_k=top_k)
    rows, prediction_frames = [], []
    predictions = pd.read_csv(paths.predictions_csv, dtype={"uid": str})
    for _, config in selected.iterrows():
        feature_set, model_name = config["feature_set"], config["model"]
        print(f"\n=== {feature_set} + {model_name} (validation Macro-F1 {config['val_macro_f1']:.4f}) ===")
        stored = predictions[(predictions["feature_set"] == feature_set) & (predictions["model"] == model_name)]
        val, test = stored[stored["split_set"] == "val"], stored[stored["split_set"] == "test"]
        rows.append(_metric_row(feature_set, model_name, "Original", config["n_features"], config["train_time_s"],
                                val["true_label"], val[PROBABILITY_COLUMNS].to_numpy(),
                                test["true_label"], test[PROBABILITY_COLUMNS].to_numpy()))
        tabular_data = build_tabular_dataset(load_feature_set(paths, feature_set), split_table)
        sequence_data = None
        if model_type(model_name) != "classical":
            sequence_data = load_sequence_dataset(paths, feature_set, split_table, tabular_data)
        for level in levels:
            result = run_experiment(feature_set, model_name, split_table, paths, device, pca_variance=level,
                                    tabular_data=tabular_data, sequence_data=sequence_data)
            variant = f"PCA {int(level * 100)}%"
            rows.append(_metric_row(feature_set, model_name, variant, result["n_features"],
                                    round(result["train_time_s"], 2), result["val_y"], result["val_proba"],
                                    result["test_y"], result["test_proba"], pca_variance=level))
            frame = predictions_to_frame(result)
            frame.insert(2, "variant", variant)
            prediction_frames.append(frame)
            print(f"  {variant}: {result['n_features']} retained components | validation Macro-F1 "
                  f"{result['val_macro_f1']:.4f} (original {config['val_macro_f1']:.4f})")
        del sequence_data
    table = pd.DataFrame(rows)
    paths.evaluation_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths.pca_experiments_csv, index=False)
    if prediction_frames:
        pd.concat(prediction_frames, ignore_index=True).to_csv(paths.pca_predictions_csv, index=False)
    print(f"Saved {paths.pca_experiments_csv}")
    return table


def plot_pca_experiment_comparison(table, output_dir):
    """
    Two charts in pca_experiments/: validation Macro-F1 (the selection metric) and the number of model
    inputs / retained components, comparing the original features with PCA 90 % and PCA 95 % for every
    selected configuration.
    """
    folder = figure_output_dir(output_dir) / PCA_EXPERIMENT_DIR
    variants = ["Original"] + [f"PCA {int(v * 100)}%" for v in VARIANCE_LEVELS]
    table = table.assign(configuration=table["feature_set"].map(FEATURE_SET_CODES).fillna(table["feature_set"])
                         + "\n" + table["model"])
    configurations = list(dict.fromkeys(table["configuration"]))
    x = np.arange(len(configurations))
    width = 0.8 / len(variants)
    colors = ["#4C72B0", "#55A868", "#DD8452"]
    saved = []
    for column, title, file_part in [("val_macro_f1", "Validation Macro-F1", "val_macro_f1"),
                                     ("n_features", "Model inputs / retained components", "n_inputs")]:
        fig, ax = plt.subplots(figsize=(max(6.5, 1.2 * len(configurations)), 3.8))
        for i, variant in enumerate(variants):
            part = table[table["variant"] == variant].set_index("configuration").reindex(configurations)
            bars = ax.bar(x + (i - (len(variants) - 1) / 2) * width, part[column], width, label=variant, color=colors[i])
            if column == "n_features":
                ax.bar_label(bars, fmt="%d", fontsize=6)
        ax.set_title(f"{title}: original features vs PCA")
        ax.set_ylabel(title)
        if column == "val_macro_f1":
            ax.set_ylim(0, 1)
        ax.set_xticks(x, configurations, fontsize=7)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
        saved.append(save_figure(fig, folder / f"pca_experiment_{file_part}.png"))
    print(f"Saved {len(saved)} PCA-experiment charts to {folder}")
    return saved
