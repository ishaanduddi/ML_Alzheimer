# training.py
# Trains the 27 experiment configurations (3 feature sets x 9 models) for the three-class task
# 0 = CONTROL, 1 = MCI, 2 = ADRD, using the same train / validation / test
# partitions for every configuration.
#
#   - Classical models (XGBoost, SVM, Random Forest, Logistic Regression, Decision Tree, Stacking)
#     use fixed-length vectors: 78 / 78 / 156 acoustic + 24 auxiliary = 102 / 102 / 180 inputs.
#   - CNN-LSTM and CNN-BiLSTM-Attention use the frame-level sequence (39 / 39 / 78 channels, full
#     length, padded per batch and masked) in a temporal branch plus the 24 auxiliary features
#     in a dense branch; the two representations are fused (two-branch design, three logits).
#   - TempoBoostNet (hybrid): BiLSTM stage trained with a temporary head, then XGBoost on the
#     learned representation (see models.TempoBoostNet and train_sequence_model).
#   - Imputers, scalers, sequence normalisers, auxiliary scalers and PCA are fitted on TRAINING
#     data only. Class weights are computed from the TRAINING labels only.
#   - Hyperparameter choice, early stopping and model selection use the VALIDATION set only.
#   - Test-set probabilities are stored for the final evaluation but are never used to choose
#     models or hyperparameters.
#
# Class weighting - the project's existing mechanisms, computed from the three-class labels:
#   classical models : class_weight="balanced" / "balanced_subsample" inside the estimators (models.py);
#                      XGBoost: balanced sample weights (balanced_sample_weights below)
#   deep models      : compute_class_weight("balanced") -> class-weighted loss (WeightedCrossEntropy)
#   TempoBoostNet    : the same class-weighted loss for the BiLSTM stage and the same balanced sample
#                      weights as XGBoost for the XGBoost stage (each stage is weighted exactly once)
#   No oversampling or synthetic data; validation and test sets are never re-balanced.
#
# Every trained model is kept temporarily in models/_tmp; finalize_models() later copies only
# the selected ones into models/ and deletes the temporary folder.

import json
import shutil
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from feature_extraction import build_model_sequence, load_feature_set, load_sequences
from models import (CLASSICAL_MODELS, HYBRID_MODELS, MODEL_NAMES, NUM_CLASSES, TEMPOBOOSTNET_ARCHITECTURE,
                    TEMPOBOOSTNET_XGBOOST_PARAMS, TUNING_GRIDS, XGBOOST_EARLY_STOPPING_ROUNDS,
                    build_classical_model, build_deep_model, build_tempoboostnet_xgboost, build_xgboost,
                    model_type)
from utils import (AUXILIARY_FEATURE_COUNT, CACHED_FEATURE_COUNTS, CLASS_NAMES, FEATURE_SETS, ID_TO_CLASS,
                   MODEL_FOLDER_SLUGS, MODEL_INPUT_COUNTS, TASK_DESCRIPTION,
                   PROBABILITY_COLUMNS, RANDOM_STATE, SEQUENCE_DIMS, SEQUENCE_PARTS, SPECTRAL_FEATURE_COUNTS,
                   check_no_forbidden_features, is_auxiliary_column, load_json, save_json, set_seed, slugify)

# Version tag of the experiment design. Saved results / models of an older design (for example the
# three-class experiments) carry a different tag; they are archived and retrained instead of being
# silently reused.
EXPERIMENT_VERSION = "v4-3class-9models"

# ---------------------------------------------------------------------------
# Configuration (change batch sizes / epochs here)
# ---------------------------------------------------------------------------
DEEP_LEARNING_CONFIG = {               # CNN-LSTM and CNN-BiLSTM-Attention
    "learning_rate": 1e-3,
    "batch_size": 16,             # about 1 GB of GPU memory with 3,001-frame sequences; fine on a T4 / RTX 4060
    "max_epochs": 60,
    "early_stopping_patience": 10,
    "lr_reduce_patience": 4,      # halve the learning rate after 4 epochs without validation improvement
    "weight_decay": 1e-4,
    "gradient_clip_norm": 1.0,    # keeps LSTM training stable on long sequences
    "max_frames": None,           # None = use the FULL recording (the longest is 3,001 frames = 30 s)
    "num_workers": 0,
}

TEMPOBOOSTNET_TRAINING_CONFIG = {      # BiLSTM stage of TempoBoostNet (paper Table 3)
    "learning_rate": 1e-3,        # Adam, paper
    "batch_size": 32,             # paper
    "max_epochs": 100,            # paper
    # Adaptation: the weights of the epoch with the best VALIDATION Macro-F1 (temporary head) are kept,
    # and training stops after 20 epochs without improvement (None = always run all 100 epochs).
    "early_stopping_patience": 20,
    "lr_reduce_patience": None,   # constant learning rate (paper)
    "weight_decay": 0.0,          # L2 is applied as the paper's explicit kernel penalty (models.TempoBoostNet.l2_penalty)
    "gradient_clip_norm": 1.0,    # paper
    "max_frames": None,           # full recording (25 ms windows, 10 ms hop)
    "num_workers": 0,
}

LANGUAGE_PREFIX = "lang_"


# ---------------------------------------------------------------------------
# Class weights (existing mechanisms, three-class labels, TRAINING labels only)
# ---------------------------------------------------------------------------
def balanced_class_weights(y_train):
    """
    Weight per class = n_samples / (n_classes * n_class_samples), from the training labels, for the
    class ids 0, 1, 2. A class that is absent from the training labels (not expected with the
    stratified split) gets weight 0 instead of raising an error.
    """
    y_train = np.asarray(y_train).astype(int)
    present = np.unique(y_train)
    weights = np.zeros(NUM_CLASSES, dtype=float)
    weights[present] = compute_class_weight("balanced", classes=present, y=y_train)
    return weights


def balanced_sample_weights(y_train):
    """The same balanced weights expressed per training sample (XGBoost / TempoBoostNet XGBoost stage)."""
    return compute_sample_weight("balanced", y_train)


class WeightedCrossEntropy(nn.Module):
    """
    Class-weighted cross-entropy on three logits per recording (nn.CrossEntropyLoss(weight=...)).
    The weights are the project's balanced class weights (balanced_class_weights, training labels);
    the weighted losses are divided by the sum of the weights of the batch.
    """

    def __init__(self, class_weights, device=None):
        super().__init__()
        weights = torch.tensor(np.asarray(class_weights), dtype=torch.float32, device=device)
        self.loss = nn.CrossEntropyLoss(weight=weights)

    def forward(self, logits, targets):
        self.loss.weight = self.loss.weight.to(logits.device)
        return self.loss(logits, targets.long())


def _softmax(scores):
    scores = np.asarray(scores, dtype=float)
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def predict_probabilities(model, X):
    """
    (n, 3) class probabilities [P(CONTROL), P(MCI), P(ADRD)] of a fitted classifier. The columns are
    placed by the model's classes_, so the order always matches CLASS_NAMES (a class the model never
    saw gets probability 0). A model that only exposes decision scores is mapped through a softmax
    (only the ranking of such scores is meaningful, they are not calibrated probabilities).
    """
    if hasattr(model, "predict_proba"):
        raw = np.asarray(model.predict_proba(X), dtype=float)
    else:
        raw = _softmax(np.asarray(model.decision_function(X), dtype=float).reshape(len(X), -1))
    classes = np.asarray(getattr(model, "classes_", np.arange(raw.shape[1]))).astype(int)
    probabilities = np.zeros((raw.shape[0], NUM_CLASSES), dtype=float)
    probabilities[:, classes] = raw
    return probabilities


# ---------------------------------------------------------------------------
# Tabular data (classical models)
# ---------------------------------------------------------------------------
def build_tabular_dataset(features_df, split_table, include_demographics=True, include_language=False):
    """
    Join the cached features with the partitions and demographics.
    Returns {"feature_columns": [...], "train"/"val"/"test": {"X", "y", "uids"}}.
    Inputs: acoustic features (static + delta + delta-delta), prosodic, voice quality, age and gender
    (and language one-hot columns only in the optional ablation). The class label comes from the
    split table, matched by UID.
    """
    acoustic_columns = [c for c in features_df.columns if c != "uid"]
    if features_df["uid"].duplicated().any():
        raise ValueError("The feature table contains duplicated UIDs.")
    # The merge is done on the UID, so every feature row stays attached to its own label.
    merged = split_table[["uid", "split_set", "label", "age", "gender", "language"]].merge(
        features_df, on="uid", how="inner", validate="one_to_one")
    missing = len(split_table) - len(merged)
    if missing:
        print(f"  Warning: {missing} recordings in the split table have no extracted features and are skipped.")

    feature_columns = list(acoustic_columns)
    if include_demographics:
        merged["demo_age"] = pd.to_numeric(merged["age"], errors="coerce")
        gender = merged["gender"].astype(str).str.strip().str.lower()
        merged["demo_gender_female"] = np.select([gender == "female", gender == "male"], [1.0, 0.0], np.nan)
        feature_columns += ["demo_age", "demo_gender_female"]
    if include_language:
        for language in sorted(split_table["language"].dropna().str.lower().unique()):
            column = f"{LANGUAGE_PREFIX}{language}"
            merged[column] = (merged["language"].str.lower() == language).astype(float)
            feature_columns.append(column)

    check_no_forbidden_features(feature_columns)
    X = merged[feature_columns].astype(float).replace([np.inf, -np.inf], np.nan)

    data = {"feature_columns": feature_columns}
    for split_name in ["train", "val", "test"]:
        rows = (merged["split_set"] == split_name).to_numpy()
        data[split_name] = {"X": X.to_numpy()[rows], "y": merged["label"].to_numpy()[rows].astype(int),
                            "uids": merged["uid"].to_numpy()[rows]}
    return data


def build_preprocessor(model_name, pca_variance=None):
    """Median imputation + standard scaling (+ optional PCA), fitted on training data only."""
    if model_name == "Stacking" and pca_variance is None:
        # The stacking base models impute/scale inside their own pipelines (per CV fold).
        return FunctionTransformer()
    steps = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    if pca_variance is not None:
        steps.append(("pca", PCA(n_components=pca_variance, svd_solver="full", random_state=RANDOM_STATE)))
    return Pipeline(steps)


def fit_xgboost_with_early_stopping(X_train, y_train, X_val, y_val, **params):
    """
    Find the number of trees with early stopping on the validation set, then refit a clean
    model with exactly that many trees (so prediction and SHAP use the same trees).
    Balanced sample weights (from the training labels only) compensate for class imbalance.
    """
    weights = balanced_sample_weights(y_train)
    probe = build_xgboost(early_stopping_rounds=XGBOOST_EARLY_STOPPING_ROUNDS, **params)
    probe.fit(X_train, y_train, sample_weight=weights, eval_set=[(X_val, y_val)], verbose=False)
    params = {**params, "n_estimators": int(probe.best_iteration) + 1}
    model = build_xgboost(**params)
    model.fit(X_train, y_train, sample_weight=weights)
    return model, params


def train_classical_model(model_name, data, pca_variance=None):
    """
    Fit the preprocessing on the training data, then try every hyperparameter combination in
    models.TUNING_GRIDS[model_name]: each one is trained on the TRAINING set and scored on the
    VALIDATION set with Macro-F1. The best combination is kept.
    Returns (pipeline, selected_params).
    """
    preprocessor = build_preprocessor(model_name, pca_variance).fit(data["train"]["X"])
    X_train = preprocessor.transform(data["train"]["X"])
    X_val = preprocessor.transform(data["val"]["X"])
    y_train, y_val = data["train"]["y"], data["val"]["y"]

    best_model, best_params, best_f1 = None, None, -1.0
    for params in TUNING_GRIDS[model_name]:
        if model_name == "XGBoost":
            model, params = fit_xgboost_with_early_stopping(X_train, y_train, X_val, y_val, **params)
        else:
            model = build_classical_model(model_name, **params)
            model.fit(X_train, y_train)
        val_pred = predict_probabilities(model, X_val).argmax(axis=1)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        if len(TUNING_GRIDS[model_name]) > 1:
            print(f"    {params} -> validation Macro-F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_model, best_params, best_f1 = model, params, val_f1
    return Pipeline([("preprocessor", preprocessor), ("model", best_model)]), best_params


def model_input_size(pipeline, data):
    preprocessor = pipeline.named_steps["preprocessor"]
    if isinstance(preprocessor, Pipeline) and "pca" in preprocessor.named_steps:
        return int(preprocessor.named_steps["pca"].n_components_)
    return len(data["feature_columns"])


# ---------------------------------------------------------------------------
# Sequence data (deep learning models and TempoBoostNet)
# ---------------------------------------------------------------------------
def auxiliary_lookup(tabular_data):
    """
    The 24 auxiliary utterance-level features (17 prosodic, 5 voice quality, age, gender) of every
    UID, taken from the tabular data. Returns (column names, {uid: raw values with NaN}).
    """
    columns = [c for c in tabular_data["feature_columns"] if is_auxiliary_column(c)]
    index = [tabular_data["feature_columns"].index(c) for c in columns]
    lookup = {}
    for split_name in ["train", "val", "test"]:
        part = tabular_data[split_name]
        for uid, row in zip(part["uids"], part["X"][:, index]):
            lookup[uid] = row
    return columns, lookup


def build_sequence_dataset(sequences, split_table, expected_channels=None, auxiliary=None):
    """
    Returns {"train"/"val"/"test": {"sequences": [...], "auxiliary": (n, 24) or None, "y", "uids"},
    "auxiliary_columns": [...]} using the shared partitions. Labels always come from the split table
    (matched by UID). expected_channels (utils.SEQUENCE_DIMS: 39 / 39 / 78) is checked for every
    sequence. auxiliary = (columns, {uid: values}) from auxiliary_lookup().
    """
    if split_table["uid"].duplicated().any():
        raise ValueError("The split table contains duplicated UIDs.")
    table = split_table[split_table["uid"].isin(sequences.keys())]
    if auxiliary is not None:
        table = table[table["uid"].isin(auxiliary[1].keys())]
    missing = len(split_table) - len(table)
    if missing:
        print(f"  Warning: {missing} recordings in the split table have no sequence / auxiliary features "
              "and are skipped.")
    if expected_channels is not None:
        wrong = [uid for uid in table["uid"] if sequences[uid].shape[1] != expected_channels]
        if wrong:
            raise ValueError(f"{len(wrong)} sequences do not have {expected_channels} channels (e.g. {wrong[:3]}).")
    data = {"auxiliary_columns": list(auxiliary[0]) if auxiliary is not None else []}
    for split_name in ["train", "val", "test"]:
        part = table[table["split_set"] == split_name]
        uids = part["uid"].to_numpy()
        data[split_name] = {
            "sequences": [sequences[uid] for uid in uids],
            "auxiliary": (np.vstack([auxiliary[1][uid] for uid in uids]).astype(float)
                          if auxiliary is not None and len(uids) else None),
            "y": part["label"].to_numpy().astype(int), "uids": uids}
    return data


def load_sequence_dataset(paths, feature_set, split_table, tabular_data=None):
    """Load the cached sequences of one feature set, attach the auxiliary features and split them."""
    if tabular_data is None:
        tabular_data = build_tabular_dataset(load_feature_set(paths, feature_set), split_table)
    return build_sequence_dataset(load_sequences(paths, feature_set), split_table,
                                  expected_channels=SEQUENCE_DIMS[feature_set],
                                  auxiliary=auxiliary_lookup(tabular_data))


def check_uid_alignment(feature_set, tabular_data, sequence_data=None):
    """
    Check dimensions (cached features, auxiliary features, classical-model inputs) and that labels
    and UIDs agree between the tabular and the sequence data of one feature set.
    """
    columns = tabular_data["feature_columns"]
    cached = [c for c in columns if not c.startswith(("demo_", "lang_"))]
    auxiliary = [c for c in columns if is_auxiliary_column(c)]
    acoustic = [c for c in columns if c.startswith(("mfcc_", "plp_"))]
    if len(cached) != CACHED_FEATURE_COUNTS[feature_set]:
        raise ValueError(f"{feature_set}: {len(cached)} cached features, expected {CACHED_FEATURE_COUNTS[feature_set]}.")
    if len(acoustic) != SPECTRAL_FEATURE_COUNTS[feature_set]:
        raise ValueError(f"{feature_set}: {len(acoustic)} acoustic features, expected {SPECTRAL_FEATURE_COUNTS[feature_set]}.")
    if len(auxiliary) != AUXILIARY_FEATURE_COUNT:
        raise ValueError(f"{feature_set}: {len(auxiliary)} auxiliary features, expected {AUXILIARY_FEATURE_COUNT}.")
    n_inputs = len([c for c in columns if not c.startswith("lang_")])
    if n_inputs != MODEL_INPUT_COUNTS[feature_set]:
        raise ValueError(f"{feature_set}: {n_inputs} classical-model inputs, expected {MODEL_INPUT_COUNTS[feature_set]}.")
    for split_name in ["train", "val", "test"]:
        labels = set(np.unique(tabular_data[split_name]["y"]))
        if not labels <= set(range(NUM_CLASSES)):
            raise ValueError(f"{feature_set}, {split_name}: labels {labels} are not in 0 (CONTROL), 1 (MCI), 2 (ADRD).")
    if sequence_data is None:
        return True
    for split_name in ["train", "val", "test"]:
        tab = dict(zip(tabular_data[split_name]["uids"], tabular_data[split_name]["y"]))
        seq = dict(zip(sequence_data[split_name]["uids"], sequence_data[split_name]["y"]))
        if set(tab) != set(seq):
            print(f"  Warning ({feature_set}, {split_name}): {len(set(tab) ^ set(seq))} UIDs are not shared "
                  "by the tabular and the sequence data.")
        mismatched = [uid for uid in set(tab) & set(seq) if tab[uid] != seq[uid]]
        if mismatched:
            raise ValueError(f"Label mismatch between tabular and sequence data for {len(mismatched)} UIDs.")
    return True


def fit_sequence_normalizer(train_sequences):
    """Per-channel mean and std over all TRAINING frames (computed incrementally to save memory)."""
    total, sums, squares = 0, 0.0, 0.0
    for sequence in train_sequences:
        values = sequence.astype(np.float64)
        total += len(values)
        sums = sums + values.sum(axis=0)
        squares = squares + (values ** 2).sum(axis=0)
    mean = sums / total
    std = np.sqrt(np.maximum(squares / total - mean ** 2, 1e-12))
    return mean.astype(np.float32), std.astype(np.float32)


def fit_sequence_pca(train_sequences, mean, std, variance, frame_step=5):
    """Frame-level PCA fitted on (every 5th) normalised TRAINING frame."""
    frames = np.concatenate([((s - mean) / std)[::frame_step] for s in train_sequences])
    return PCA(n_components=variance, svd_solver="full", random_state=RANDOM_STATE).fit(frames)


def fit_auxiliary_preprocessor(train_auxiliary):
    """Median imputation + standard scaling of the 24 auxiliary features, fitted on TRAINING rows only."""
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]).fit(train_auxiliary)


class SequenceDataset(Dataset):
    """Normalised (and optionally PCA-projected) frame sequences, scaled auxiliary features and labels."""

    def __init__(self, sequences, auxiliary, labels, mean, std, max_frames, pca=None):
        self.sequences = sequences
        self.auxiliary = auxiliary
        self.labels = labels
        self.mean, self.std = mean, std
        self.max_frames = max_frames
        self.pca = pca

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        # max_frames = None keeps the whole recording (slicing with None does not cut anything).
        x = (self.sequences[index][:self.max_frames] - self.mean) / self.std
        if self.pca is not None:
            x = self.pca.transform(x)
        auxiliary = None
        if self.auxiliary is not None:
            auxiliary = torch.tensor(self.auxiliary[index], dtype=torch.float32)
        return torch.tensor(x, dtype=torch.float32), auxiliary, int(self.labels[index])


def collate_padded(batch):
    """Pad sequences in a batch to the same length and remember the real lengths."""
    sequences, auxiliary, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    auxiliary = None if auxiliary[0] is None else torch.stack(auxiliary)
    return pad_sequence(sequences, batch_first=True), lengths, auxiliary, torch.tensor(labels, dtype=torch.long)


def make_loader(dataset, batch_size, shuffle, num_workers=0):
    generator = torch.Generator().manual_seed(RANDOM_STATE)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_padded,
                      num_workers=num_workers, generator=generator,
                      pin_memory=torch.cuda.is_available())


def _to_device(auxiliary, device):
    return None if auxiliary is None else auxiliary.to(device)


# ---------------------------------------------------------------------------
# Deep learning training loop
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_network(model, loader, device, criterion=None):
    """(n, 3) probabilities [CONTROL, MCI, ADRD] (softmax of the three logits), and the mean loss."""
    model.eval()
    probabilities, total_loss, count = [], 0.0, 0
    for x, lengths, auxiliary, y in loader:
        logits = model(x.to(device), lengths.to(device), _to_device(auxiliary, device))
        if criterion is not None:
            total_loss += criterion(logits, y.to(device)).item() * len(y)
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        count += len(y)
    return (np.concatenate(probabilities),
            (total_loss / count if criterion is not None else None))


def train_network(model, train_loader, val_loader, y_val, class_weights, config, device):
    """
    Adam + class-weighted cross-entropy (weights from the training labels), optional explicit
    L2 kernel penalty (TempoBoostNet). After each epoch the validation Macro-F1 is computed; the best
    epoch's weights are kept (in memory). Optional learning-rate halving (lr_reduce_patience) and
    early stopping (early_stopping_patience) on validation Macro-F1.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config.get("weight_decay", 0.0))
    scheduler = None
    if config.get("lr_reduce_patience"):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                               patience=config["lr_reduce_patience"])
    criterion = WeightedCrossEntropy(class_weights, device)
    has_penalty = hasattr(model, "l2_penalty")
    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    if has_penalty:
        history["l2_penalty"] = []
    best_f1, best_state, best_epoch, epochs_without_improvement = -1.0, None, 0, 0
    patience = config.get("early_stopping_patience")

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        running_loss, running_penalty, seen = 0.0, 0.0, 0
        for x, lengths, auxiliary, y in train_loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x, lengths, _to_device(auxiliary, device)), y)
            total = loss
            penalty = model.l2_penalty() if has_penalty else None
            if penalty is not None:
                total = loss + penalty
                running_penalty += penalty.item() * len(y)
            total.backward()
            if config["gradient_clip_norm"]:
                nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
            running_loss += loss.item() * len(y)
            seen += len(y)

        val_proba, val_loss = predict_network(model, val_loader, device, criterion)
        val_f1 = f1_score(y_val, val_proba.argmax(axis=1), average="macro")
        if scheduler is not None:
            scheduler.step(val_f1)
        history["train_loss"].append(running_loss / seen)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_f1)
        if has_penalty:
            history["l2_penalty"].append(running_penalty / seen)
        print(f"    epoch {epoch:3d} | train loss {running_loss / seen:.4f} | "
              f"val loss {val_loss:.4f} | val Macro-F1 {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, best_epoch, epochs_without_improvement = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
            if patience and epochs_without_improvement >= patience:
                print(f"    early stopping - best epoch {best_epoch} (val Macro-F1 {best_f1:.4f})")
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    return model, history


@torch.no_grad()
def extract_representations(network, loader, device):
    """TempoBoostNet: fixed-length BiLSTM (+ auxiliary) representations, in loader order (eval mode)."""
    network.eval()
    representations = []
    for x, lengths, auxiliary, _ in loader:
        representation = network.representation(x.to(device), lengths.to(device), _to_device(auxiliary, device))
        representations.append(representation.cpu().numpy())
    return np.concatenate(representations).astype(np.float32)


def train_sequence_model(model_name, sequence_data, device, pca_variance=None):
    """
    Train CNN-LSTM, CNN-BiLSTM-Attention or TempoBoostNet and predict validation/test probabilities.

    TempoBoostNet (two stages, training data only):
      1. BiLSTM stage: the network with its temporary head (Dense(32, swish) + auxiliary branch ->
         three logits) is trained with the class-weighted loss on the training partition; the epoch with
         the best validation Macro-F1 is kept.
      2. XGBoost stage: the output layer is no longer used; every TRAINING recording is encoded
         (eval mode) into the fixed-length representation (256-d temporal sum + auxiliary representation)
         and XGBoost (paper hyperparameters) is fitted on these training representations with balanced
         sample weights. Validation / test recordings are only encoded and predicted.
    """
    hybrid = model_name in HYBRID_MODELS
    config = TEMPOBOOSTNET_TRAINING_CONFIG if hybrid else DEEP_LEARNING_CONFIG
    train, val, test = sequence_data["train"], sequence_data["val"], sequence_data["test"]

    mean, std = fit_sequence_normalizer(train["sequences"])
    pca = fit_sequence_pca(train["sequences"], mean, std, pca_variance) if pca_variance else None
    n_features = int(pca.n_components_) if pca is not None else train["sequences"][0].shape[1]

    auxiliary_columns = sequence_data.get("auxiliary_columns", [])
    auxiliary_preprocessor = fit_auxiliary_preprocessor(train["auxiliary"]) if auxiliary_columns else None

    def scaled_auxiliary(part):
        if auxiliary_preprocessor is None:
            return None
        return auxiliary_preprocessor.transform(part["auxiliary"]).astype(np.float32)

    def loader(part, shuffle):
        dataset = SequenceDataset(part["sequences"], scaled_auxiliary(part), part["y"], mean, std,
                                  config["max_frames"], pca)
        return make_loader(dataset, config["batch_size"], shuffle, config["num_workers"])

    train_loader, val_loader, test_loader = loader(train, True), loader(val, False), loader(test, False)
    class_weights = balanced_class_weights(train["y"])

    set_seed(RANDOM_STATE)
    start = time.time()
    network = build_deep_model(model_name, n_features, len(auxiliary_columns))
    network, history = train_network(network, train_loader, val_loader, val["y"], class_weights, config, device)

    xgboost_stage = None
    if hybrid:
        train_representation = extract_representations(network, loader(train, False), device)
        val_representation = extract_representations(network, val_loader, device)
        test_representation = extract_representations(network, test_loader, device)
        xgboost_stage = build_tempoboostnet_xgboost()
        xgboost_stage.fit(train_representation, train["y"], sample_weight=balanced_sample_weights(train["y"]))
        val_proba = xgboost_stage.predict_proba(val_representation)
        test_proba = xgboost_stage.predict_proba(test_representation)
        head_val_proba = predict_network(network, val_loader, device)[0]
        history["temporary_head_val_macro_f1"] = float(f1_score(val["y"], head_val_proba.argmax(axis=1),
                                                                average="macro"))
        history["representation_dim"] = int(train_representation.shape[1])
        print(f"    XGBoost stage fitted on {train_representation.shape[0]} training representations "
              f"({train_representation.shape[1]} dimensions)")
    else:
        val_proba = predict_network(network, val_loader, device)[0]
        test_proba = predict_network(network, test_loader, device)[0]
    train_time = time.time() - start
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.empty_cache()   # free GPU memory before the next configuration

    selected = {}
    if hybrid:
        selected = {"architecture": TEMPOBOOSTNET_ARCHITECTURE, "xgboost": TEMPOBOOSTNET_XGBOOST_PARAMS,
                    "best_epoch": history["best_epoch"]}
    return {"model": network, "xgboost_stage": xgboost_stage, "val_proba": val_proba, "test_proba": test_proba,
            "history": history, "train_time_s": train_time, "n_features": n_features,
            "n_auxiliary": len(auxiliary_columns), "auxiliary_columns": auxiliary_columns,
            "auxiliary_preprocessor": auxiliary_preprocessor, "selected_params": selected,
            "normalizer": {"mean": mean, "std": std}, "sequence_pca": pca, "max_frames": config["max_frames"]}


# ---------------------------------------------------------------------------
# One experiment = one (feature set, model) configuration
# ---------------------------------------------------------------------------
def run_experiment(feature_set, model_name, split_table, paths, device, pca_variance=None,
                   include_language=False, tabular_data=None, sequence_data=None):
    set_seed(RANDOM_STATE)
    kind = model_type(model_name)
    result = {"feature_set": feature_set, "model_name": model_name, "model_type": kind,
              "pca_variance": pca_variance, "include_language": include_language}

    if kind == "classical":
        data = tabular_data or build_tabular_dataset(load_feature_set(paths, feature_set), split_table,
                                                     include_language=include_language)
        start = time.time()
        pipeline, selected_params = train_classical_model(model_name, data, pca_variance)
        result["train_time_s"] = time.time() - start
        result["selected_params"] = selected_params
        result["val_proba"] = predict_probabilities(pipeline, data["val"]["X"])
        result["test_proba"] = predict_probabilities(pipeline, data["test"]["X"])
        result["n_features"] = model_input_size(pipeline, data)
        result["n_auxiliary"] = len([c for c in data["feature_columns"] if is_auxiliary_column(c)])
        result["model"] = pipeline
        result["feature_columns"] = data["feature_columns"]
        # Median-imputed training matrix, kept as background data for LIME/SHAP.
        result["training_data"] = SimpleImputer(strategy="median").fit_transform(data["train"]["X"])
        result["history"] = None
    else:
        data = sequence_data or load_sequence_dataset(paths, feature_set, split_table, tabular_data)
        result.update(train_sequence_model(model_name, data, device, pca_variance))

    for split_name in ["val", "test"]:
        result[f"{split_name}_y"] = data[split_name]["y"]
        result[f"{split_name}_uids"] = data[split_name]["uids"]
    result["val_macro_f1"] = f1_score(result["val_y"], result["val_proba"].argmax(axis=1), average="macro")
    return result


def predictions_to_frame(result):
    frames = []
    for split_name in ["val", "test"]:
        frame = pd.DataFrame(result[f"{split_name}_proba"], columns=PROBABILITY_COLUMNS)
        frame.insert(0, "true_label", result[f"{split_name}_y"])
        frame.insert(0, "uid", result[f"{split_name}_uids"])
        frame.insert(0, "split_set", split_name)
        frame.insert(0, "model", result["model_name"])
        frame.insert(0, "feature_set", result["feature_set"])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


PREDICTION_COLUMNS = ["feature_set", "model", "split_set", "uid", "true_label"] + PROBABILITY_COLUMNS
SUMMARY_COLUMNS = ["feature_set", "model", "model_type", "n_features", "n_auxiliary", "train_time_s",
                   "val_macro_f1", "selected_params", "experiment_version"]


def _replace_rows(csv_path, new_rows, feature_set, model_name):
    if csv_path.exists():
        existing = pd.read_csv(csv_path, dtype={"uid": str})
        keep = ~((existing["feature_set"] == feature_set) & (existing["model"] == model_name))
        new_rows = pd.concat([existing[keep], new_rows], ignore_index=True)
    new_rows.to_csv(csv_path, index=False)
    return new_rows


def _archive_rows(paths, rows, name):
    """Keep rows of an older experiment design in results/evaluation/archive/ instead of deleting them."""
    if rows is None or rows.empty:
        return
    paths.archive_dir.mkdir(parents=True, exist_ok=True)
    target = paths.archive_dir / f"{name}_before_{EXPERIMENT_VERSION}.csv"
    if target.exists():
        rows = pd.concat([pd.read_csv(target, dtype={"uid": str}), rows], ignore_index=True)
    rows.to_csv(target, index=False)
    print(f"  Archived {len(rows)} rows of older results in {target}")


def remove_outdated_results(paths):
    """
    Load the training summary and histories, keeping only rows of the current experiment design
    (EXPERIMENT_VERSION, the nine current models, the three current feature sets). Older rows - for
    example the binary results - are moved to results/evaluation/archive/ (not lost) and the
    matching prediction rows are removed, so the evaluation only sees results of the three-class task.
    """
    summary = pd.read_csv(paths.training_summary_csv) if paths.training_summary_csv.exists() \
        else pd.DataFrame(columns=SUMMARY_COLUMNS)
    if "experiment_version" not in summary.columns:
        summary["experiment_version"] = None
    current = ((summary["experiment_version"] == EXPERIMENT_VERSION) & summary["model"].isin(MODEL_NAMES)
               & summary["feature_set"].isin(FEATURE_SETS))
    if not current.all():
        print(f"Moving {int((~current).sum())} outdated rows out of the training summary "
              "(older experiment design, e.g. the binary version).")
        _archive_rows(paths, summary[~current], "training_summary")
    summary = summary[current].reset_index(drop=True)
    summary.to_csv(paths.training_summary_csv, index=False)

    kept = set(zip(summary["feature_set"], summary["model"]))
    if paths.predictions_csv.exists():
        predictions = pd.read_csv(paths.predictions_csv, dtype={"uid": str})
        has_columns = all(c in predictions.columns for c in PREDICTION_COLUMNS)
        keep = np.array([has_columns and (fs, m) in kept
                         for fs, m in zip(predictions["feature_set"], predictions["model"])], dtype=bool)
        if (~keep).any():
            _archive_rows(paths, predictions[~keep], "predictions")
        predictions = predictions[keep]
        predictions.reindex(columns=PREDICTION_COLUMNS).to_csv(paths.predictions_csv, index=False)

    histories = load_json(paths.training_histories_json, default={})
    histories = {key: value for key, value in histories.items()
                 if tuple(key.split(" | ")) in kept}
    save_json(histories, paths.training_histories_json)
    return summary, histories


def run_all_experiments(split_table, paths, device, feature_sets=None, model_names=None,
                        force_retrain=False):
    """
    Train every (feature set, model) configuration (3 x 9 = 27 by default). Finished configurations
    are skipped unless force_retrain=True, so an interrupted Colab session can simply be re-run.
    """
    feature_sets = feature_sets or FEATURE_SETS
    model_names = model_names or MODEL_NAMES
    paths.evaluation_dir.mkdir(parents=True, exist_ok=True)
    summary, histories = remove_outdated_results(paths)

    for feature_set in feature_sets:
        tabular_data = build_tabular_dataset(load_feature_set(paths, feature_set), split_table)
        check_uid_alignment(feature_set, tabular_data)
        print(f"{feature_set}: {len(tabular_data['feature_columns'])} classical-model inputs "
              f"({SPECTRAL_FEATURE_COUNTS[feature_set]} acoustic + {AUXILIARY_FEATURE_COUNT} auxiliary); "
              f"sequence models: {SEQUENCE_DIMS[feature_set]} channels per frame + {AUXILIARY_FEATURE_COUNT} "
              "auxiliary features")
        sequence_data = None
        for model_name in model_names:
            already_done = ((summary["feature_set"] == feature_set) & (summary["model"] == model_name)).any()
            if already_done and not force_retrain and saved_model_exists(paths, feature_set, model_name):
                print(f"[skip] {feature_set} + {model_name} already trained")
                continue
            print(f"\n=== {feature_set} + {model_name} ===")
            if model_type(model_name) != "classical" and sequence_data is None:
                sequence_data = load_sequence_dataset(paths, feature_set, split_table, tabular_data)
                check_uid_alignment(feature_set, tabular_data, sequence_data)

            result = run_experiment(feature_set, model_name, split_table, paths, device,
                                    tabular_data=tabular_data, sequence_data=sequence_data)
            print(f"  validation Macro-F1 = {result['val_macro_f1']:.4f} "
                  f"| training time {result['train_time_s']:.1f} s")

            _replace_rows(paths.predictions_csv, predictions_to_frame(result), feature_set, model_name)
            summary_row = pd.DataFrame([{
                "feature_set": feature_set, "model": model_name, "model_type": result["model_type"],
                "n_features": result["n_features"], "n_auxiliary": result.get("n_auxiliary", 0),
                "train_time_s": round(result["train_time_s"], 2), "val_macro_f1": result["val_macro_f1"],
                "selected_params": json.dumps(result["selected_params"], default=str),
                "experiment_version": EXPERIMENT_VERSION}])
            summary = _replace_rows(paths.training_summary_csv, summary_row, feature_set, model_name)
            if result["history"] is not None:
                histories[f"{feature_set} | {model_name}"] = result["history"]
                save_json(histories, paths.training_histories_json)
            save_model_artifacts(result, temporary_model_dir(paths, feature_set, model_name))
        del sequence_data
    return summary


# ---------------------------------------------------------------------------
# Optional language ablation (language is NOT part of the primary experiment)
# ---------------------------------------------------------------------------
def run_language_ablation(split_table, paths, results_df):
    """Retrain the best classical model of each feature set with and without language one-hot inputs."""
    from evaluation import compute_metrics

    rows = []
    for feature_set in FEATURE_SETS:
        candidates = results_df[(results_df["feature_set"] == feature_set) &
                                (results_df["model"].isin(CLASSICAL_MODELS))]
        if candidates.empty:
            continue
        model_name = candidates.sort_values("val_macro_f1", ascending=False).iloc[0]["model"]
        for include_language in [False, True]:
            result = run_experiment(feature_set, model_name, split_table, paths, device=None,
                                    include_language=include_language)
            val_metrics = compute_metrics(result["val_y"], result["val_proba"])
            test_metrics = compute_metrics(result["test_y"], result["test_proba"])
            rows.append({"feature_set": feature_set, "model": model_name,
                         "language_included": include_language, "n_features": result["n_features"],
                         "val_macro_f1": val_metrics["macro_f1"], "test_accuracy": test_metrics["accuracy"],
                         "test_macro_f1": test_metrics["macro_f1"],
                         "test_balanced_accuracy": test_metrics["balanced_accuracy"]})
            print(f"{feature_set} + {model_name} | language={include_language} | "
                  f"val Macro-F1 {val_metrics['macro_f1']:.4f}")
    ablation = pd.DataFrame(rows)
    ablation.to_csv(paths.evaluation_dir / "language_ablation.csv", index=False)
    return ablation


# ---------------------------------------------------------------------------
# Saving and loading models
# ---------------------------------------------------------------------------
def temporary_model_dir(paths, feature_set, model_name):
    return paths.temp_models_dir / MODEL_FOLDER_SLUGS[feature_set] / slugify(model_name)


def final_model_dir(paths, feature_set, model_name):
    return paths.models_dir / f"{MODEL_FOLDER_SLUGS[feature_set]}__{slugify(model_name)}"


def find_model_dir(paths, feature_set, model_name):
    """
    Folder of the saved model of the CURRENT experiment version. The temporary folder (freshly
    trained) is checked first, then the final folder (after the model-saving section). Folders
    left over from an older version of the code are ignored.
    """
    for folder in [temporary_model_dir(paths, feature_set, model_name),
                   final_model_dir(paths, feature_set, model_name)]:
        info = load_json(folder / "model_info.json")
        if info is not None and info.get("experiment_version") == EXPERIMENT_VERSION:
            return folder
    raise FileNotFoundError(f"No saved model for {feature_set} + {model_name}. Run the training sections first.")


def saved_model_exists(paths, feature_set, model_name):
    try:
        find_model_dir(paths, feature_set, model_name)
        return True
    except FileNotFoundError:
        return False


def save_model_artifacts(result, folder):
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    info = {
        "model_name": result["model_name"],
        "feature_set": result["feature_set"],
        "model_type": result["model_type"],
        "n_features": int(result["n_features"]),
        "n_auxiliary": int(result.get("n_auxiliary", 0)),
        "val_macro_f1": float(result["val_macro_f1"]),
        "class_names": CLASS_NAMES,
        "class_label_mapping": {str(k): v for k, v in ID_TO_CLASS.items()},
        "task": TASK_DESCRIPTION,
        "include_language": result["include_language"],
        "selected_params": result.get("selected_params", {}),
        "experiment_version": EXPERIMENT_VERSION,
        "saved": f"{datetime.now():%Y-%m-%d %H:%M}",
    }
    if result["model_type"] == "classical":
        info["feature_columns"] = result["feature_columns"]
        joblib.dump(result["model"], folder / "pipeline.joblib")
        np.save(folder / "training_data.npy", result["training_data"])
        if result["model_name"] == "XGBoost":
            result["model"].named_steps["model"].save_model(folder / "xgboost_model.json")
    else:
        info["sequence_parts"] = SEQUENCE_PARTS[result["feature_set"]]
        info["max_frames"] = result["max_frames"]
        info["auxiliary_columns"] = result.get("auxiliary_columns", [])
        np.savez(folder / "sequence_normalizer.npz", **result["normalizer"])
        torch.save(result["model"].state_dict(), folder / "model.pt")
        if result.get("auxiliary_preprocessor") is not None:
            joblib.dump(result["auxiliary_preprocessor"], folder / "auxiliary_preprocessor.joblib")
        if result["model_type"] == "hybrid":
            info["architecture"] = TEMPOBOOSTNET_ARCHITECTURE
            info["xgboost_params"] = TEMPOBOOSTNET_XGBOOST_PARAMS
            info["representation_columns"] = result["model"].representation_names(info["auxiliary_columns"])
            joblib.dump(result["xgboost_stage"], folder / "xgboost_stage.joblib")
    save_json(info, folder / "model_info.json")


def load_model_artifacts(folder, device="cpu"):
    info = load_json(folder / "model_info.json")
    artifacts = {"info": info}
    if info["model_type"] == "classical":
        artifacts["pipeline"] = joblib.load(folder / "pipeline.joblib")
        artifacts["training_data"] = np.load(folder / "training_data.npy")
        return artifacts

    normalizer = np.load(folder / "sequence_normalizer.npz")
    artifacts["mean"], artifacts["std"] = normalizer["mean"], normalizer["std"]
    auxiliary_file = folder / "auxiliary_preprocessor.joblib"
    artifacts["auxiliary_preprocessor"] = joblib.load(auxiliary_file) if auxiliary_file.exists() else None
    network = build_deep_model(info["model_name"], info["n_features"], info.get("n_auxiliary", 0),
                               architecture=info.get("architecture"))
    network.load_state_dict(torch.load(folder / "model.pt", map_location=device))
    artifacts["model"] = network.to(device).eval()
    if info["model_type"] == "hybrid":
        artifacts["xgboost_stage"] = joblib.load(folder / "xgboost_stage.joblib")
    return artifacts


def predict_single_recording(artifacts, utterance_features, sequences, demographics, device="cpu"):
    """
    Class probabilities [P(CONTROL), P(MCI), P(ADRD)] for one recording.
    utterance_features: dict from feature_extraction.extract_features_from_audio
    sequences: {"mfcc": array, "plp": array} (static 13-coefficient sequences; the 39-channel
    sequences are derived from them automatically);
    demographics: {"demo_age", "demo_gender_female"}
    """
    info = artifacts["info"]
    values = {**utterance_features, **demographics}
    if info["model_type"] == "classical":
        x = np.array([[values.get(c, np.nan) for c in info["feature_columns"]]], dtype=float)
        x[~np.isfinite(x)] = np.nan
        return predict_probabilities(artifacts["pipeline"], x)[0]

    sequence = build_model_sequence(sequences, info["sequence_parts"])
    if sequence.shape[1] != len(artifacts["mean"]):
        raise ValueError(f"Sequence has {sequence.shape[1]} channels but the model expects {len(artifacts['mean'])}.")
    auxiliary = None
    if artifacts.get("auxiliary_preprocessor") is not None:
        raw = np.array([[values.get(c, np.nan) for c in info["auxiliary_columns"]]], dtype=float)
        raw[~np.isfinite(raw)] = np.nan
        auxiliary = artifacts["auxiliary_preprocessor"].transform(raw).astype(np.float32)
    dataset = SequenceDataset([sequence], auxiliary, [0], artifacts["mean"], artifacts["std"], info.get("max_frames"))
    loader = make_loader(dataset, batch_size=1, shuffle=False)
    if info["model_type"] == "hybrid":
        representation = extract_representations(artifacts["model"], loader, device)
        return artifacts["xgboost_stage"].predict_proba(representation)[0]
    return predict_network(artifacts["model"], loader, device)[0][0]


def finalize_models(paths, results_df, keep_temporary=False):
    """
    Copy only the essential models from models/_tmp into models/:
      - the best model (validation Macro-F1) for each feature set
      - the best classical model overall (used for SHAP/LIME and the app explanations)
    and write models/model_registry.json. Model folders of OLDER experiment versions are not touched.
    """
    selections = {}
    for feature_set in FEATURE_SETS:
        part = results_df[results_df["feature_set"] == feature_set]
        if part.empty:
            continue
        best = part.sort_values("val_macro_f1", ascending=False).iloc[0]
        selections.setdefault((feature_set, best["model"]), []).append(f"best_{feature_set}")
    classical = results_df[results_df["model"].isin(CLASSICAL_MODELS)]
    if not classical.empty:
        best = classical.sort_values("val_macro_f1", ascending=False).iloc[0]
        selections.setdefault((best["feature_set"], best["model"]), []).append("explainability_model")

    overall_best = results_df.sort_values("val_macro_f1", ascending=False).iloc[0]
    entries = []
    for (feature_set, model_name), roles in selections.items():
        source = find_model_dir(paths, feature_set, model_name)
        target = final_model_dir(paths, feature_set, model_name)
        if source != target:
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)
        info = load_json(target / "model_info.json")
        row = results_df[(results_df["feature_set"] == feature_set) & (results_df["model"] == model_name)].iloc[0]
        entries.append({
            "model_name": model_name,
            "feature_extraction_method": feature_set,
            "model_type": info["model_type"],
            "model_path": target.relative_to(paths.root).as_posix(),
            "roles": roles,
            "is_overall_best": bool(feature_set == overall_best["feature_set"] and model_name == overall_best["model"]),
            "feature_configuration": {
                "input": "utterance-level vector" if info["model_type"] == "classical"
                else "frame-level sequence + 24 auxiliary features",
                "n_model_inputs": info["n_features"],
                "n_auxiliary_inputs": info.get("n_auxiliary", 0),
                "sequence_parts": info.get("sequence_parts"),
                "feature_columns": info.get("feature_columns"),
                "auxiliary_columns": info.get("auxiliary_columns"),
            },
            "class_label_mapping": info["class_label_mapping"],
            "validation_macro_f1": float(row["val_macro_f1"]),
            "test_macro_f1": float(row["test_macro_f1"]),
        })

    # Remove model folders of THIS experiment version that are no longer selected (older versions are kept).
    selected_folders = {final_model_dir(paths, fs, m) for fs, m in selections}
    for folder in paths.models_dir.glob("*__*"):
        info = load_json(folder / "model_info.json") if folder.is_dir() else None
        if (info is not None and folder not in selected_folders
                and info.get("experiment_version") == EXPERIMENT_VERSION):
            shutil.rmtree(folder)
            print(f"Removed outdated model folder {folder.name}")

    registry = {"class_names": CLASS_NAMES, "class_label_mapping": {str(k): v for k, v in ID_TO_CLASS.items()},
                "task": TASK_DESCRIPTION,
                "selection_metric": "validation Macro-F1", "experiment_version": EXPERIMENT_VERSION,
                "models": entries}
    save_json(registry, paths.model_registry_json)
    if not keep_temporary and paths.temp_models_dir.exists():
        shutil.rmtree(paths.temp_models_dir)
        print("Removed temporary model folder models/_tmp")
    print(f"Saved model registry: {paths.model_registry_json}")
    return registry
