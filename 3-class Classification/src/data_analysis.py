# data_analysis.py
# Dataset exploration for the three-class task (0 = CONTROL, 1 = MCI, 2 = ADRD = ProbableAD + AD +
# PPA): class distributions (original labels, final classes, per partition), demographics, language /
# corpus distribution, missing values and a concise Markdown dataset summary. Every chart is saved as
# its own 300-DPI PNG in results/dataset_analysis/. Feature correlation analysis lives in feature_analysis.py.

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from utils import (CLASS_COLORS, CLASS_NAMES, DIAGNOSIS_MAPPING, apply_paper_style, dataframe_to_markdown,
                   figure_output_dir, map_diagnosis, save_figure, split_summary)

apply_paper_style()

METADATA_COLUMNS = ["uid", "age", "gender", "split", "hash", "filesize_kb", "diagnosis",
                    "race", "language", "handedness", "education", "corpus"]
PARTITIONS = ["train", "val", "test"]
PARTITION_LABELS = ["Train", "Validation", "Test"]


def _annotate_bars(ax, bars, total=None):
    for bar in bars:
        height = bar.get_height()
        if not np.isfinite(height):
            continue
        text = f"{int(height)}"
        if total:
            text += f"\n({100 * height / total:.1f}%)"
        ax.annotate(text, (bar.get_x() + bar.get_width() / 2, height),
                    ha="center", va="bottom", fontsize=8)


def _grouped_bars(ax, crosstab, categories, colors):
    x = np.arange(len(crosstab.index))
    width = 0.8 / len(categories)
    for i, category in enumerate(categories):
        bars = ax.bar(x + (i - (len(categories) - 1) / 2) * width, crosstab[category], width,
                      color=colors[category], label=category)
        _annotate_bars(ax, bars)
    return x


def plot_class_distribution(table, output_dir):
    """
    Separate images (300 DPI) in output_dir:
      class_distribution_original_labels.png - original diagnosis labels coloured by final class
      class_distribution_final_classes.png   - final three-class distribution (CONTROL / MCI / ADRD)
      class_distribution_by_partition.png    - final classes per train/val/test (if 'split_set' exists)
    output_dir may also be an old-style file path; its folder is then used.
    """
    folder = figure_output_dir(output_dir)
    saved = []

    original_counts = table["original_diagnosis"].value_counts()
    colors = [CLASS_COLORS.get(map_diagnosis(label), "grey") for label in original_counts.index]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    bars = ax.bar(original_counts.index.astype(str), original_counts.values, color=colors)
    _annotate_bars(ax, bars)
    ax.set_title("Original diagnosis labels (colour = final class)")
    ax.set_ylabel("Recordings")
    ax.margins(y=0.15)
    ax.legend(handles=[Patch(color=CLASS_COLORS[c], label=c) for c in CLASS_NAMES], title="Final class")
    saved.append(save_figure(fig, folder / "class_distribution_original_labels.png"))

    final_counts = table["final_diagnosis"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    bars = ax.bar(CLASS_NAMES, final_counts.values, color=[CLASS_COLORS[c] for c in CLASS_NAMES])
    _annotate_bars(ax, bars, total=final_counts.sum())
    ax.set_title("Final classes (ADRD = ProbableAD + AD + PPA)")
    ax.set_ylabel("Recordings")
    ax.margins(y=0.18)
    saved.append(save_figure(fig, folder / "class_distribution_final_classes.png"))

    if "split_set" in table.columns:
        crosstab = pd.crosstab(table["split_set"], table["final_diagnosis"]).reindex(
            index=PARTITIONS, columns=CLASS_NAMES, fill_value=0)
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        x = _grouped_bars(ax, crosstab, CLASS_NAMES, CLASS_COLORS)
        ax.set_xticks(x, PARTITION_LABELS)
        ax.set_title("Final classes per partition")
        ax.set_ylabel("Recordings")
        ax.margins(y=0.15)
        ax.legend(title="Final class")
        saved.append(save_figure(fig, folder / "class_distribution_by_partition.png"))
    return saved


def plot_demographic_distribution(table, output_dir):
    """
    Separate images (300 DPI) in output_dir:
      age_distribution_histogram.png - age density per final class
      age_distribution_boxplot.png   - age per final class (CONTROL / MCI / ADRD)
      gender_distribution.png        - gender proportions within each final class
    """
    folder = figure_output_dir(output_dir)
    saved = []

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    sns.histplot(data=table, x="age", hue="final_diagnosis", hue_order=CLASS_NAMES,
                 palette=[CLASS_COLORS[c] for c in CLASS_NAMES], element="step", stat="density",
                 common_norm=False, bins=25, ax=ax)
    ax.set_title("Age distribution by final class")
    ax.set_xlabel("Age (years)")
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title("Final class")
    saved.append(save_figure(fig, folder / "age_distribution_histogram.png"))

    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    sns.boxplot(data=table, x="final_diagnosis", y="age", hue="final_diagnosis", order=CLASS_NAMES,
                hue_order=CLASS_NAMES, palette=[CLASS_COLORS[c] for c in CLASS_NAMES], legend=False, ax=ax)
    ax.set_title("Age by final class")
    ax.set_xlabel("")
    ax.set_ylabel("Age (years)")
    saved.append(save_figure(fig, folder / "age_distribution_boxplot.png"))

    gender = pd.crosstab(table["final_diagnosis"], table["gender"], normalize="index") * 100
    gender = gender.reindex(CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    gender.plot(kind="bar", ax=ax, color=["#8172B3", "#64B5CD", "#999999"][:gender.shape[1]])
    ax.set_title("Gender within each final class")
    ax.set_ylabel("Percentage of class (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Gender")
    saved.append(save_figure(fig, folder / "gender_distribution.png"))
    return saved


def plot_language_corpus_distribution(table, output_dir):
    """
    Separate images (300 DPI) in output_dir (descriptive only - language and corpus are NOT model inputs):
      language_distribution.png - language by final class
      corpus_distribution.png   - recordings per corpus, stacked by final class
    """
    folder = figure_output_dir(output_dir)
    class_colors = [CLASS_COLORS[c] for c in CLASS_NAMES]
    saved = []

    language = pd.crosstab(table["language"], table["final_diagnosis"]).reindex(columns=CLASS_NAMES, fill_value=0)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    language.plot(kind="bar", ax=ax, color=class_colors)
    ax.set_title("Language by final class")
    ax.set_ylabel("Recordings")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Final class")
    saved.append(save_figure(fig, folder / "language_distribution.png"))

    corpus = pd.crosstab(table["corpus"], table["final_diagnosis"]).reindex(columns=CLASS_NAMES, fill_value=0)
    corpus = corpus.loc[corpus.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(5.6, max(3.8, 0.32 * len(corpus) + 1.2)))
    corpus.plot(kind="barh", stacked=True, ax=ax, color=class_colors)
    ax.set_title("Recordings per corpus (colour = final class)")
    ax.set_xlabel("Recordings")
    ax.set_ylabel("")
    ax.legend(title="Final class")
    saved.append(save_figure(fig, folder / "corpus_distribution.png"))
    return saved


def missing_value_table(table):
    columns = [c for c in METADATA_COLUMNS if c in table.columns]
    missing = table[columns].isna().sum()
    return pd.DataFrame({
        "column": missing.index,
        "missing": missing.values,
        "missing_percent": (100 * missing.values / len(table)).round(1),
    })


def demographics_by_class(table):
    rows = []
    for class_name in CLASS_NAMES:
        part = table[table["final_diagnosis"] == class_name]
        rows.append({
            "class": class_name,
            "recordings": len(part),
            "age_mean": round(part["age"].mean(), 1),
            "age_std": round(part["age"].std(), 1),
            "female_percent": round(100 * (part["gender"].astype(str).str.lower() == "female").mean(), 1),
        })
    return pd.DataFrame(rows)


def run_dataset_exploration(metadata, output_dir):
    """Create the exploration figures (one PNG per chart) for the full dataset (before splitting)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = plot_class_distribution(metadata, output_dir)
    saved += plot_demographic_distribution(metadata, output_dir)
    saved += plot_language_corpus_distribution(metadata, output_dir)
    print(f"Saved {len(saved)} exploration figures to {output_dir}: " + ", ".join(p.name for p in saved))
    return saved


def write_dataset_summary(metadata, integrity, split_table, output_path):
    """Concise Markdown summary of the dataset, label mapping and partitions."""
    original = metadata["original_diagnosis"].value_counts().rename_axis("original_diagnosis").reset_index(name="recordings")
    original["final_class"] = original["original_diagnosis"].apply(map_diagnosis).fillna("UNMAPPED")

    final = metadata["final_diagnosis"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    final_table = pd.DataFrame({"class_id": list(range(len(CLASS_NAMES))), "final_class": CLASS_NAMES,
                                "recordings": final.values, "percent": (100 * final.values / final.sum()).round(1)})

    mapping_table = pd.DataFrame({"normalised original label": list(DIAGNOSIS_MAPPING.keys()),
                                  "final class": list(DIAGNOSIS_MAPPING.values())})
    corpus_table = pd.crosstab(metadata["corpus"], metadata["final_diagnosis"]).reindex(
        columns=CLASS_NAMES, fill_value=0).reset_index()
    language_table = pd.crosstab(metadata["language"], metadata["final_diagnosis"]).reindex(
        columns=CLASS_NAMES, fill_value=0).reset_index()

    lines = [
        "# Dataset Summary",
        f"_Generated: {datetime.now():%Y-%m-%d %H:%M}_",
        "",
        "## Overview",
        f"- Total recordings: **{integrity['total_recordings']}**",
        f"- Unique UIDs: **{integrity['unique_uids']}** (maximum recordings per UID: {integrity['max_recordings_per_uid']})",
        f"- Duplicate UID rows: {integrity['duplicate_uid_rows']}; duplicate recording hashes: {integrity['duplicate_recording_hashes']}",
        f"- Missing audio files: {integrity['missing_audio_files']}; audio files without metadata: {integrity['audio_files_without_metadata']}",
        f"- Unmapped diagnosis labels: {integrity['unmapped_labels']}",
        f"- Participant note: {integrity['participant_note']}",
        "",
        "## Original diagnosis distribution",
        dataframe_to_markdown(original),
        "",
        "## Diagnosis mapping",
        "ProbableAD, AD and PPA are grouped into one class, **ADRD** (Alzheimer's disease and related "
        "dementias); MCI is a separate class. The task is therefore a three-class problem: CONTROL (0), "
        "MCI (1) and ADRD (2).",
        "",
        dataframe_to_markdown(mapping_table),
        "",
        "## Final three-class distribution",
        dataframe_to_markdown(final_table, "{:.1f}"),
        "",
        "## Demographics by final class",
        dataframe_to_markdown(demographics_by_class(metadata), "{:.1f}"),
        "",
        "## Language by final class (descriptive; not a model input)",
        dataframe_to_markdown(language_table),
        "",
        "## Corpus by final class",
        "Some corpora contain only one class, so corpus is strongly related to the diagnosis. Corpus is "
        "therefore **not** used as a model input (it would let a model learn the recording source instead of "
        "speech characteristics).",
        "",
        dataframe_to_markdown(corpus_table),
        "",
        "## Missing values",
        dataframe_to_markdown(missing_value_table(metadata), "{:.1f}"),
        "",
        "race, handedness and education have many missing values and are excluded from the model inputs.",
    ]
    if split_table is not None:
        lines += [
            "",
            "## Train / validation / test partitions",
            f"Strategy: {split_table.attrs.get('split_strategy', 'see the notebook split section')}",
            "",
            dataframe_to_markdown(split_summary(split_table)),
        ]
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved dataset summary: {output_path}")
