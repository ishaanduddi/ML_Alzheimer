# utils.py
# Shared helpers used by every other module: project paths, the central diagnosis mapping
# (5 original labels -> binary task CONTROL vs Cognitive Impairment), the definition of the
# three feature sets, dataset loading, integrity checks, leakage-safe train/validation/test
# splitting, random seeds, device selection and small file helpers.

import json
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

RANDOM_STATE = 42

# Name of the dataset folder supplied by the faculty (discovered during inspection).
DATASET_FOLDER_NAME = "2_alzheimer_s_Dementia"
AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac")

# ---------------------------------------------------------------------------
# Binary classification task
# ---------------------------------------------------------------------------
# Class 0 = CONTROL, class 1 = Cognitive Impairment (MCI + ADRD). The positive class is
# deliberately NOT called "ADRD" or "AD": it also contains MCI, which is not Alzheimer's disease.
CLASS_NAMES = ["CONTROL", "Cognitive Impairment"]
# File- and column-safe version of the class names (prob_<KEY> columns, file names).
CLASS_KEYS = ["CONTROL", "COGNITIVE_IMPAIRMENT"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {index: name for index, name in enumerate(CLASS_NAMES)}
CLASS_KEY_OF = dict(zip(CLASS_NAMES, CLASS_KEYS))
NEGATIVE_CLASS = 0
POSITIVE_CLASS = 1
POSITIVE_CLASS_NAME = CLASS_NAMES[POSITIVE_CLASS]
POSITIVE_CLASS_DESCRIPTION = "Cognitive Impairment (MCI + ADRD)"
PROBABILITY_COLUMNS = [f"prob_{key}" for key in CLASS_KEYS]
CLASS_COLORS = {"CONTROL": "#4C72B0", "Cognitive Impairment": "#C44E52"}

# Diagnostic sub-groups. They are used ONLY for descriptive analysis and to stratify the
# validation split (so the MCI / ADRD composition of the positive class is the same in every
# partition); the models only ever see the binary label.
DIAGNOSIS_GROUPS = ["CONTROL", "MCI", "ADRD"]
DIAGNOSIS_GROUP_COLORS = {"CONTROL": "#4C72B0", "MCI": "#DD8452", "ADRD": "#C44E52"}
# Keys are *normalised* labels (upper case, spaces/underscores/hyphens removed),
# so "Control", "CONTROL" and "Probable AD" are all handled. ADRD = ProbableAD + AD + PPA.
DIAGNOSIS_GROUP_MAPPING = {
    "CONTROL": "CONTROL",
    "MCI": "MCI",
    "PROBABLEAD": "ADRD",
    "AD": "ADRD",
    "PPA": "ADRD",
}
GROUP_TO_CLASS = {"CONTROL": "CONTROL", "MCI": POSITIVE_CLASS_NAME, "ADRD": POSITIVE_CLASS_NAME}
# Original label -> binary class (CONTROL / Cognitive Impairment).
DIAGNOSIS_MAPPING = {label: GROUP_TO_CLASS[group] for label, group in DIAGNOSIS_GROUP_MAPPING.items()}

# ---------------------------------------------------------------------------
# Figure settings shared by all plotting modules (publication quality, e.g. IEEE papers)
# ---------------------------------------------------------------------------
FIGURE_DPI = 300                      # every PNG is saved at 300 DPI
PAPER_STYLE = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.title_fontsize": 9,
    "figure.titlesize": 12,
}

# ---------------------------------------------------------------------------
# The three feature sets
# ---------------------------------------------------------------------------
# Every set contains static + delta + delta-delta cepstral statistics (mean + std of 13
# coefficients each) plus 24 auxiliary utterance-level features:
#   17 prosodic + 5 voice quality (cached with the acoustic features) + 2 demographics
#   (age, gender; added from the metadata when the model inputs are built).
#
#   Set  | acoustic (static + delta + delta-delta) | auxiliary | classical inputs | sequence channels
#   FS-A | MFCC 26 + 26 + 26 = 78                  | 24        | 102              | 39
#   FS-B | PLP  26 + 26 + 26 = 78                  | 24        | 102              | 39
#   FS-C | MFCC + PLP 52 + 52 + 52 = 156           | 24        | 180              | 78
FEATURE_SETS = ["MFCC", "PLP", "MFCC+PLP"]
FEATURE_SET_CODES = {"MFCC": "FS-A", "PLP": "FS-B", "MFCC+PLP": "FS-C"}
FEATURE_SET_LABELS = {
    "MFCC": "FS-A: MFCC (static + delta + delta-delta) + auxiliary",
    "PLP": "FS-B: PLP (static + delta + delta-delta) + auxiliary",
    "MFCC+PLP": "FS-C: MFCC + PLP (static + delta + delta-delta) + auxiliary",
}
FEATURE_SET_COLORS = {"MFCC": "#4C72B0", "PLP": "#55A868", "MFCC+PLP": "#8172B3"}
# Slugs of the feature-cache files (features_<slug>.csv). They are the versioned "_dynamic" cache
# names, so an old static-only cache (features_mfcc.csv, 13 static coefficients) can never be
# mistaken for one of the three feature sets (see feature_extraction.validate_feature_cache).
FEATURE_SET_SLUGS = {"MFCC": "mfcc_dynamic", "PLP": "plp_dynamic", "MFCC+PLP": "mfcc_plp_dynamic"}
# Slugs of the model folders (models/<slug>__<model>); different from older project versions.
MODEL_FOLDER_SLUGS = {"MFCC": "fsA_mfcc", "PLP": "fsB_plp", "MFCC+PLP": "fsC_mfcc_plp"}

N_CEPSTRAL_COEFFICIENTS = 13
# Utterance-level column groups (see feature_extraction.FEATURE_GROUP_PATTERNS).
# Column names: mfcc_<i>_<mean|std>, mfcc_delta_<i>_<mean|std>, mfcc_delta2_<i>_<mean|std> (same for plp).
SPECTRAL_GROUPS = {
    "MFCC": ["mfcc", "mfcc_delta", "mfcc_delta2"],
    "PLP": ["plp", "plp_delta", "plp_delta2"],
    "MFCC+PLP": ["mfcc", "mfcc_delta", "mfcc_delta2", "plp", "plp_delta", "plp_delta2"],
}
SHARED_GROUPS = ["prosodic", "voice_quality"]
SHARED_GROUP_SIZES = {"prosodic": 17, "voice_quality": 5}
DEMOGRAPHIC_COLUMNS = ["demo_age", "demo_gender_female"]
AUXILIARY_PREFIXES = ("pros_", "vq_", "demo_")

# 2 statistics (mean, std) x 13 coefficients = 26 columns per spectral group.
SPECTRAL_FEATURE_COUNTS = {fs: len(groups) * 2 * N_CEPSTRAL_COEFFICIENTS for fs, groups in SPECTRAL_GROUPS.items()}
# Columns of the cached CSV files (acoustic + prosodic + voice quality; demographics are not cached).
CACHED_FEATURE_COUNTS = {fs: n + sum(SHARED_GROUP_SIZES.values()) for fs, n in SPECTRAL_FEATURE_COUNTS.items()}
AUXILIARY_FEATURE_COUNT = sum(SHARED_GROUP_SIZES.values()) + len(DEMOGRAPHIC_COLUMNS)    # 24
MODEL_INPUT_COUNTS = {fs: n + AUXILIARY_FEATURE_COUNT for fs, n in SPECTRAL_FEATURE_COUNTS.items()}

# Frame-level sequences for the sequence models. Each "part" is one cached NPZ file with
# 39 channels = 13 static | 13 delta | 13 delta-delta per 10 ms frame; MFCC+PLP concatenates
# the two parts along the channel axis (MFCC channels first).
SEQUENCE_PARTS = {"MFCC": ["mfcc_dynamic"], "PLP": ["plp_dynamic"], "MFCC+PLP": ["mfcc_dynamic", "plp_dynamic"]}
SEQUENCE_PART_DIMS = {"mfcc_dynamic": 3 * N_CEPSTRAL_COEFFICIENTS, "plp_dynamic": 3 * N_CEPSTRAL_COEFFICIENTS}
SEQUENCE_DIMS = {fs: sum(SEQUENCE_PART_DIMS[p] for p in parts) for fs, parts in SEQUENCE_PARTS.items()}

# Metadata columns that must never be used as model input.
FORBIDDEN_FEATURE_COLUMNS = {
    "uid", "hash", "race", "handedness", "corpus", "filesize_kb", "split",
    "split_set", "diagnosis", "original_diagnosis", "final_diagnosis", "diagnosis_group", "label",
    "education", "language", "audio_path", "audio_exists",
}
# Model input columns must start with one of these prefixes.
# "lang_" columns are only created in the optional language ablation.
ALLOWED_FEATURE_PREFIXES = ("mfcc_", "plp_", "pros_", "vq_", "demo_", "lang_")

_CEPSTRAL_NAME = re.compile(r"^(mfcc|plp)(_delta2|_delta)?_(\d+)_(mean|std)$")


def feature_display_name(name):
    """
    Readable feature name for plots and reports, so static, delta and delta-delta features
    are easy to tell apart: 'mfcc_3_mean' -> 'MFCC c3 mean', 'mfcc_delta_3_std' ->
    'MFCC delta c3 std', 'plp_delta2_0_mean' -> 'PLP delta-delta c0 mean'. Other names are unchanged.
    """
    match = _CEPSTRAL_NAME.match(str(name))
    if not match:
        return str(name)
    stream, order, index, statistic = match.groups()
    order_name = {None: "", "_delta": " delta", "_delta2": " delta-delta"}[order]
    return f"{stream.upper()}{order_name} c{index} {statistic}"


def feature_group_name(name):
    """Group of one model input column (used to summarise explanations and analyses by group)."""
    match = _CEPSTRAL_NAME.match(str(name))
    if match:
        stream, order = match.group(1), match.group(2)
        return f"{stream.upper()} " + {None: "static", "_delta": "delta", "_delta2": "delta-delta"}[order]
    for prefix, group in [("pros_", "Prosodic"), ("vq_", "Voice quality"), ("demo_", "Demographics"),
                          ("lang_", "Language")]:
        if str(name).startswith(prefix):
            return group
    return "Other"


def is_auxiliary_column(name):
    """True for the 24 auxiliary utterance-level inputs (prosodic, voice quality, demographics)."""
    return str(name).startswith(AUXILIARY_PREFIXES)


class ProjectPaths:
    """All input and output locations, built from one project root folder."""

    def __init__(self, project_root, dataset_dir=None):
        self.root = Path(project_root).resolve()
        self.dataset_dir = Path(dataset_dir).resolve() if dataset_dir else self.root / DATASET_FOLDER_NAME

        self.metadata_csv = self.dataset_dir / "metadata.csv"
        self.train_labels_csv = self.dataset_dir / "train_labels.csv"
        self.test_labels_csv = self.dataset_dir / "test_labels.csv"
        # train_audios_sample/ only contains copies of 15 training files, so it is not used.
        self.audio_dirs = {
            "train": self.dataset_dir / "train_audios",
            "test": self.dataset_dir / "test_audios",
        }

        self.features_dir = self.root / "features"
        self.models_dir = self.root / "models"
        self.temp_models_dir = self.models_dir / "_tmp"
        self.results_dir = self.root / "results"
        self.dataset_analysis_dir = self.results_dir / "dataset_analysis"
        self.preprocessing_dir = self.results_dir / "preprocessing"
        self.feature_analysis_dir = self.results_dir / "feature_analysis"
        self.evaluation_dir = self.results_dir / "evaluation"
        self.explainability_dir = self.results_dir / "explainability"

        self.split_table_csv = self.dataset_analysis_dir / "data_splits.csv"
        self.sample_registry_json = self.results_dir / "sample_registry.json"
        self.model_registry_json = self.models_dir / "model_registry.json"
        self.classification_report_md = self.results_dir / "classification_report.md"
        self.model_results_csv = self.results_dir / "model_results.csv"
        self.predictions_csv = self.evaluation_dir / "predictions.csv"
        self.training_summary_csv = self.evaluation_dir / "training_summary.csv"
        self.training_histories_json = self.evaluation_dir / "training_histories.json"
        self.pca_experiments_csv = self.evaluation_dir / "pca_experiments.csv"
        self.pca_predictions_csv = self.evaluation_dir / "pca_predictions.csv"
        self.archive_dir = self.evaluation_dir / "archive"

    def create_output_dirs(self):
        for folder in [self.features_dir, self.models_dir, self.results_dir,
                       self.dataset_analysis_dir, self.preprocessing_dir,
                       self.feature_analysis_dir, self.evaluation_dir,
                       self.explainability_dir]:
            folder.mkdir(parents=True, exist_ok=True)

    def check_dataset(self):
        """Raise a clear error if the dataset files are not where we expect them."""
        required = [self.metadata_csv, self.train_labels_csv, self.test_labels_csv,
                    *self.audio_dirs.values()]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Dataset files not found. Check PROJECT_ROOT / DATASET_DIR.\nMissing:\n  "
                + "\n  ".join(missing))
        print(f"Dataset folder found: {self.dataset_dir}")


# ---------------------------------------------------------------------------
# Reproducibility and device
# ---------------------------------------------------------------------------
def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device(verbose=True):
    """Use a CUDA GPU when one is available (Colab T4, RTX 4060), otherwise the CPU."""
    import torch
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            props = torch.cuda.get_device_properties(0)
            print(f"Using GPU: {torch.cuda.get_device_name(0)} "
                  f"({props.total_memory / 1024 ** 3:.1f} GB)")
    else:
        device = torch.device("cpu")
        if verbose:
            print("No CUDA GPU detected - using CPU (deep learning models will be slower).")
    return device


# ---------------------------------------------------------------------------
# Diagnosis mapping
# ---------------------------------------------------------------------------
def normalise_label(label):
    return re.sub(r"[\s_\-]", "", str(label)).upper()


def _is_missing(label):
    return label is None or (isinstance(label, float) and np.isnan(label))


def map_diagnosis_group(label):
    """Original diagnosis label -> CONTROL / MCI / ADRD (descriptive sub-group). Unknown labels return None."""
    if _is_missing(label):
        return None
    return DIAGNOSIS_GROUP_MAPPING.get(normalise_label(label))


def map_diagnosis(label):
    """Original diagnosis label -> binary class (CONTROL / Cognitive Impairment). Unknown labels return None."""
    if _is_missing(label):
        return None
    return DIAGNOSIS_MAPPING.get(normalise_label(label))


def add_binary_labels(table):
    """
    (Re)compute diagnosis_group (CONTROL / MCI / ADRD), final_diagnosis (CONTROL / Cognitive
    Impairment) and label (0 / 1) from original_diagnosis. Used for the metadata and for split
    tables saved by an older (three-class) version of the project, so the labels are always binary.
    """
    table = table.copy()
    table["diagnosis_group"] = table["original_diagnosis"].apply(map_diagnosis_group)
    table["final_diagnosis"] = table["original_diagnosis"].apply(map_diagnosis)
    table["label"] = table["final_diagnosis"].map(CLASS_TO_ID)
    return table


# ---------------------------------------------------------------------------
# Dataset loading and integrity checks
# ---------------------------------------------------------------------------
def build_audio_index(paths):
    """Return {uid: audio_path} for every audio file in the train/test audio folders."""
    index = {}
    for folder in paths.audio_dirs.values():
        if not folder.exists():
            continue
        for file in folder.iterdir():
            if file.suffix.lower() in AUDIO_EXTENSIONS:
                index.setdefault(file.stem, file)
    return index


def find_audio_file(paths, uid):
    for folder in paths.audio_dirs.values():
        for extension in AUDIO_EXTENSIONS:
            candidate = folder / f"{uid}{extension}"
            if candidate.exists():
                return candidate
    return None


def load_dataset_table(paths, verbose=True):
    """
    Load metadata.csv and add:
      original_diagnosis - copy of the original label (kept for reference)
      diagnosis_group    - CONTROL / MCI / ADRD (descriptive only, never a model input)
      final_diagnosis    - CONTROL / Cognitive Impairment (None if the label is unknown)
      label              - integer class id (0 = CONTROL, 1 = Cognitive Impairment)
      audio_path, audio_exists
    The original CSV files are only read, never modified.
    """
    metadata = pd.read_csv(paths.metadata_csv)
    for column in ["uid", "diagnosis", "split"]:
        if column not in metadata.columns:
            raise ValueError(f"metadata.csv has no '{column}' column. Found: {list(metadata.columns)}")

    metadata["uid"] = metadata["uid"].astype(str).str.strip()
    metadata["split"] = metadata["split"].astype(str).str.strip().str.lower()
    metadata["original_diagnosis"] = metadata["diagnosis"].astype(str).str.strip()
    metadata = add_binary_labels(metadata)

    audio_index = build_audio_index(paths)
    metadata["audio_path"] = metadata["uid"].map(lambda uid: str(audio_index[uid]) if uid in audio_index else None)
    metadata["audio_exists"] = metadata["audio_path"].notna()

    if verbose:
        print(f"Loaded {len(metadata)} rows from {paths.metadata_csv.name}")
        print("\nOriginal diagnosis distribution (before mapping):")
        print(metadata["original_diagnosis"].value_counts().to_string())
        report_unmapped_labels(metadata)
        print("\nDiagnostic sub-groups (descriptive only):")
        print(metadata["diagnosis_group"].value_counts().reindex(DIAGNOSIS_GROUPS, fill_value=0).to_string())
        print("\nBinary class distribution (0 = CONTROL, 1 = Cognitive Impairment = MCI + ADRD):")
        print(metadata["final_diagnosis"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_string())
    return metadata


def report_unmapped_labels(metadata):
    unmapped = metadata[metadata["final_diagnosis"].isna()]
    if len(unmapped) == 0:
        print("\nAll original diagnosis labels were mapped successfully.")
    else:
        print(f"\nWARNING: {len(unmapped)} rows have labels that are not in DIAGNOSIS_MAPPING. "
              "They are NOT assigned to any class and will be excluded:")
        print(unmapped["original_diagnosis"].value_counts().to_string())
    return unmapped


def verify_label_files(metadata, paths):
    """
    Cross-check metadata diagnoses against train_labels.csv / test_labels.csv.
    The label files are one-hot coded with the three original groups (diagnosis_control,
    diagnosis_mci, diagnosis_adrd), so they are compared with diagnosis_group.
    """
    report = {}
    for split_name, csv_path in [("train", paths.train_labels_csv), ("test", paths.test_labels_csv)]:
        labels = pd.read_csv(csv_path)
        labels["uid"] = labels["uid"].astype(str).str.strip()
        label_columns = [c for c in labels.columns if c.lower().startswith("diagnosis_")]
        column_to_group = {c: c.split("_", 1)[1].upper() for c in label_columns}

        labels["label_file_group"] = labels[label_columns].idxmax(axis=1).map(column_to_group)
        not_one_hot = int((labels[label_columns].sum(axis=1) != 1).sum())

        split_uids = set(metadata.loc[metadata["split"] == split_name, "uid"])
        merged = labels.merge(metadata[["uid", "diagnosis_group"]], on="uid", how="left")
        mismatches = int((merged["label_file_group"] != merged["diagnosis_group"]).sum())

        report[split_name] = {
            "rows": len(labels),
            "label_columns": label_columns,
            "duplicate_uids": int(labels["uid"].duplicated().sum()),
            "rows_not_one_hot": not_one_hot,
            "uids_missing_from_metadata": len(set(labels["uid"]) - set(metadata["uid"])),
            "uids_match_metadata_split": set(labels["uid"]) == split_uids,
            "label_mismatches_with_mapping": mismatches,
        }
    return report


def check_dataset_integrity(metadata, paths, verbose=True):
    """Missing values, duplicate UIDs/recordings, missing audio and label-file consistency."""
    recordings_per_uid = metadata["uid"].value_counts()
    integrity = {
        "total_recordings": int(len(metadata)),
        "unique_uids": int(metadata["uid"].nunique()),
        "duplicate_uid_rows": int(metadata["uid"].duplicated().sum()),
        "duplicate_recording_hashes": int(metadata["hash"].duplicated().sum()) if "hash" in metadata else None,
        "max_recordings_per_uid": int(recordings_per_uid.max()),
        "missing_audio_files": int((~metadata["audio_exists"]).sum()),
        "unmapped_labels": int(metadata["final_diagnosis"].isna().sum()),
        "missing_values": {col: int(n) for col, n in metadata.isna().sum().items() if n > 0
                           and col not in ("final_diagnosis", "diagnosis_group", "label", "audio_path")},
        "split_counts": metadata["split"].value_counts().to_dict(),
        "label_file_check": verify_label_files(metadata, paths),
    }
    audio_index = build_audio_index(paths)
    integrity["audio_files_without_metadata"] = len(set(audio_index) - set(metadata["uid"]))

    if integrity["max_recordings_per_uid"] == 1:
        integrity["participant_note"] = (
            "Every UID has exactly one recording. The dataset does not contain a separate "
            "participant/speaker identifier, so it cannot be verified whether two different "
            "UIDs belong to the same person. UIDs are therefore treated as the grouping unit.")
    else:
        integrity["participant_note"] = (
            "Some UIDs have more than one recording; splitting is grouped by UID so that "
            "all recordings of one UID stay in the same partition.")

    if verbose:
        for key, value in integrity.items():
            if key != "label_file_check":
                print(f"{key}: {value}")
        print("label_file_check:")
        for split_name, info in integrity["label_file_check"].items():
            print(f"  {split_name}: {info}")
    return integrity


# ---------------------------------------------------------------------------
# Leakage-safe data splitting
# ---------------------------------------------------------------------------
# The validation split is stratified by the diagnostic sub-group (CONTROL / MCI / ADRD) with the
# same integer codes (0 / 1 / 2), seed and procedure as the earlier three-class version of the
# project. This reproduces EXACTLY the same train / validation / test membership, and stratifying
# by sub-group also stratifies the binary label (CONTROL vs MCI + ADRD).
GROUP_STRATUM = {group: index for index, group in enumerate(DIAGNOSIS_GROUPS)}


def _group_percentages(groups):
    return groups.value_counts(normalize=True).reindex(DIAGNOSIS_GROUPS, fill_value=0) * 100


def validate_official_split(usable, max_percentage_difference=5.0):
    """The official split is valid if it has train and test rows and similar sub-group ratios."""
    splits = set(usable["split"].unique())
    if not {"train", "test"}.issubset(splits) or not splits.issubset({"train", "test"}):
        return False, f"Unexpected split values: {sorted(splits)}"
    train_pct = _group_percentages(usable.loc[usable["split"] == "train", "diagnosis_group"])
    test_pct = _group_percentages(usable.loc[usable["split"] == "test", "diagnosis_group"])
    largest_difference = float((train_pct - test_pct).abs().max())
    if largest_difference > max_percentage_difference:
        return False, f"Class ratios differ by {largest_difference:.1f} percentage points"
    return True, f"Official split is valid (largest class-ratio difference {largest_difference:.1f} points)"


def _take_one_stratified_group_fold(frame, n_splits, group_column, random_state, stratify_column="stratum"):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rest_index, fold_index = next(splitter.split(frame, frame[stratify_column], groups=frame[group_column]))
    return frame.iloc[rest_index], frame.iloc[fold_index]


def create_data_splits(metadata, validation_fraction=0.15, group_column="uid",
                       random_state=RANDOM_STATE, verbose=True):
    """
    Create the train / val / test partitions (column 'split_set').

    - If the official split is valid, the official test set is kept as the held-out test set and
      a stratified, group-aware validation subset is taken from the official training data.
    - Otherwise a new stratified, group-aware 80/10/10 split is created.
    Stratification uses the diagnostic sub-group (see GROUP_STRATUM), which keeps the partitions of
    the earlier project version unchanged. Only rows with a mapped diagnosis and an existing audio
    file are used (all 2,058 recordings for this dataset; MCI recordings are kept).
    """
    usable = metadata[metadata["final_diagnosis"].notna() & metadata["audio_exists"]].copy()
    usable["label"] = usable["label"].astype(int)
    usable["stratum"] = usable["diagnosis_group"].map(GROUP_STRATUM).astype(int)
    official_ok, message = validate_official_split(usable)
    if verbose:
        print(message)

    if official_ok:
        train_pool = usable[usable["split"] == "train"]
        test_part = usable[usable["split"] == "test"]
        n_splits = max(2, int(round(1 / validation_fraction)))
        train_part, val_part = _take_one_stratified_group_fold(train_pool, n_splits, group_column, random_state)
        strategy = "official test set kept; validation taken from official training set"
    else:
        rest, test_part = _take_one_stratified_group_fold(usable, 10, group_column, random_state)
        train_part, val_part = _take_one_stratified_group_fold(rest, 9, group_column, random_state)
        strategy = "new stratified group-aware 80/10/10 split"

    usable["split_set"] = None
    usable.loc[train_part.index, "split_set"] = "train"
    usable.loc[val_part.index, "split_set"] = "val"
    usable.loc[test_part.index, "split_set"] = "test"
    usable = usable.drop(columns="stratum")
    usable.attrs["split_strategy"] = strategy

    check_group_leakage(usable, group_column)
    if verbose:
        print(f"Split strategy: {strategy}")
        print("\nBinary class distribution per partition:")
        print(split_summary(usable).to_string(index=False))
        print("\nDiagnostic sub-groups per partition (descriptive):")
        print(split_summary(usable, by="group").to_string(index=False))
    return usable


def check_group_leakage(split_table, group_column="uid"):
    """Raise an error if any group (participant/UID) appears in more than one partition."""
    sets_per_group = split_table.groupby(group_column)["split_set"].nunique()
    leaking = sets_per_group[sets_per_group > 1]
    if len(leaking) > 0:
        raise ValueError(f"Leakage: {len(leaking)} groups appear in more than one partition.")
    overlap = {}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap[f"{a}/{b}"] = len(set(split_table.loc[split_table["split_set"] == a, group_column])
                                  & set(split_table.loc[split_table["split_set"] == b, group_column]))
    if any(overlap.values()):
        raise ValueError(f"Leakage: overlapping UIDs between partitions {overlap}")
    print(f"Leakage check passed: no '{group_column}' appears in more than one partition "
          f"(overlaps {overlap}).")
    return True


def compare_with_saved_split(paths, split_table):
    """
    Compare the new partitions with an existing saved split table (if any). Returns True when every
    UID is in the same partition as before (the binary conversion is expected to keep them).
    """
    if not paths.split_table_csv.exists():
        print("No saved split table yet - nothing to compare.")
        return None
    saved = pd.read_csv(paths.split_table_csv, dtype={"uid": str}).set_index("uid")["split_set"]
    current = split_table.set_index("uid")["split_set"]
    common = saved.index.intersection(current.index)
    changed = int((saved.loc[common] != current.loc[common]).sum())
    only_one = len(saved.index.symmetric_difference(current.index))
    if changed == 0 and only_one == 0:
        print(f"Partitions are identical to the saved split table ({len(common)} UIDs).")
        return True
    print(f"WARNING: {changed} UIDs changed partition and {only_one} UIDs exist in only one of the two tables.")
    return False


def split_summary(split_table, by="class"):
    """Counts per partition: by='class' (binary classes) or by='group' (CONTROL / MCI / ADRD)."""
    rows = []
    for split_name in ["train", "val", "test"]:
        part = split_table[split_table["split_set"] == split_name]
        rows.append(_summary_row(split_name, part, by))
    rows.append(_summary_row("total", split_table, by))
    return pd.DataFrame(rows)


def _summary_row(name, part, by="class"):
    column, names = ("final_diagnosis", CLASS_NAMES) if by == "class" else ("diagnosis_group", DIAGNOSIS_GROUPS)
    row = {"partition": name, "recordings": len(part)}
    counts = part[column].value_counts()
    for class_name in names:
        n = int(counts.get(class_name, 0))
        row[class_name] = f"{n} ({100 * n / max(len(part), 1):.1f}%)"
    return row


SPLIT_TABLE_COLUMNS = ["uid", "split", "split_set", "original_diagnosis", "diagnosis_group", "final_diagnosis",
                       "label", "age", "gender", "language", "corpus", "education", "audio_path"]


def save_split_table(split_table, paths):
    paths.dataset_analysis_dir.mkdir(parents=True, exist_ok=True)
    columns = [c for c in SPLIT_TABLE_COLUMNS if c in split_table.columns]
    split_table[columns].to_csv(paths.split_table_csv, index=False)
    print(f"Saved split table: {paths.split_table_csv}")


def load_split_table(paths):
    """
    Load the saved split table, refresh audio paths for the current machine and recompute the
    binary labels from original_diagnosis (a table saved by the older three-class version is
    therefore still usable and keeps its partitions).
    """
    if not paths.split_table_csv.exists():
        raise FileNotFoundError("Split table not found. Run the dataset-splitting section first.")
    table = pd.read_csv(paths.split_table_csv, dtype={"uid": str})
    table = add_binary_labels(table)
    if table["final_diagnosis"].isna().any():
        raise ValueError("The split table contains diagnosis labels that cannot be mapped to the binary classes.")
    audio_index = build_audio_index(paths)
    table["audio_path"] = table["uid"].map(lambda uid: str(audio_index[uid]) if uid in audio_index else None)
    table["label"] = table["label"].astype(int)
    return table


# ---------------------------------------------------------------------------
# Feature-column safety
# ---------------------------------------------------------------------------
def check_no_forbidden_features(feature_columns):
    """Stop immediately if an identifier, split or target column would be used as input."""
    forbidden = [c for c in feature_columns if c in FORBIDDEN_FEATURE_COLUMNS]
    unknown = [c for c in feature_columns if not c.startswith(ALLOWED_FEATURE_PREFIXES)]
    if forbidden or unknown:
        raise ValueError(f"Invalid feature columns. Forbidden: {forbidden}, unknown: {unknown}")
    return True


# ---------------------------------------------------------------------------
# Small file / formatting helpers
# ---------------------------------------------------------------------------
def _to_serialisable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (Path, set)):
        return str(value) if isinstance(value, Path) else sorted(value)
    return str(value)


def save_json(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, default=_to_serialisable)


def load_json(path, default=None):
    if not Path(path).exists():
        return default
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def dataframe_to_markdown(frame, float_format="{:.4f}"):
    """Convert a DataFrame into a Markdown table (no extra dependency needed)."""
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else float_format.format(value)
        return str(value)

    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *body])


def save_sample_registry(samples, paths, unavailable=None):
    """
    Save the explanation samples. unavailable: list of {"category", "reason"} for sample
    categories that had no eligible test recording (reported, never silently replaced).
    """
    save_json({"selected_samples": samples, "unavailable_categories": unavailable or []},
              paths.sample_registry_json)
    print(f"Saved sample registry: {paths.sample_registry_json}")


def load_sample_registry(paths):
    data = load_json(paths.sample_registry_json)
    return None if data is None else data["selected_samples"]


def load_unavailable_sample_categories(paths):
    data = load_json(paths.sample_registry_json)
    return [] if data is None else data.get("unavailable_categories", [])


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def file_name_part(text):
    """Readable, file-system safe name part: 'CNN-BiLSTM-Attention' -> 'CNN_BiLSTM_Attention'."""
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")


def figure_output_dir(output):
    """
    Plotting functions take an output FOLDER. For backward compatibility a file path such as
    'results/evaluation/confusion_matrices.png' is also accepted: its parent folder is used.
    """
    output = Path(output)
    return output.parent if output.suffix else output


def apply_paper_style():
    """Readable default font sizes for all figures (called when a plotting module is imported)."""
    import matplotlib.pyplot as plt
    plt.rcParams.update(PAPER_STYLE)


def save_figure(fig, output_path, dpi=FIGURE_DPI):
    """Save one figure as a high-resolution PNG (folder created if needed) and close it."""
    import matplotlib.pyplot as plt
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return output_path
