# models.py
# Definitions of the nine classifiers. Every model solves the three-class task
#   0 = CONTROL, 1 = MCI, 2 = ADRD (ProbableAD + AD + PPA).
#
#   Classical (fixed-length vectors: acoustic + 24 auxiliary features):
#       XGBoost, SVM (RBF), Random Forest, Logistic Regression, Decision Tree, Stacking
#   Deep learning (frame-level sequence + 24 auxiliary features, two-branch fusion):
#       CNN-LSTM, CNN-BiLSTM-Attention
#   Hybrid (paper-based, BiLSTM representation -> XGBoost):
#       TempoBoostNet
#
# The deep networks output THREE logits (softmax -> P(CONTROL), P(MCI), P(ADRD)).
# Training loops live in training.py; this file only builds the models.
#
# Class imbalance (existing mechanisms, computed from the three-class labels; weights always come from
# the TRAINING labels only, see training.py):
#   XGBoost                      -> balanced sample_weight (compute_sample_weight("balanced"))
#   SVM, Logistic Regression,
#   Decision Tree                -> class_weight="balanced"
#   Random Forest                -> class_weight="balanced_subsample"
#   Stacking                     -> its base models / meta-classifier keep their own class_weight
#                                   (SVM, Random Forest, Logistic Regression); the XGBoost base model
#                                   is unweighted (StackingClassifier cannot pass sample weights to
#                                   one base model only) - unchanged from the earlier version
#   CNN-LSTM, CNN-BiLSTM-Attention-> class-weighted loss (compute_class_weight("balanced"))
#   TempoBoostNet                -> BiLSTM stage: the same class-weighted loss; XGBoost stage: the same
#                                   balanced sample_weight as the XGBoost model (each stage weighted once)

import torch
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from xgboost import XGBClassifier

from utils import AUXILIARY_FEATURE_COUNT, CLASS_NAMES, RANDOM_STATE

NUM_CLASSES = len(CLASS_NAMES)        # 3 (CONTROL, MCI, ADRD)

MODEL_NAMES = ["XGBoost", "SVM", "Random Forest", "Logistic Regression", "Decision Tree", "Stacking",
               "CNN-LSTM", "CNN-BiLSTM-Attention", "TempoBoostNet"]
CLASSICAL_MODELS = ["XGBoost", "SVM", "Random Forest", "Logistic Regression", "Decision Tree", "Stacking"]
DEEP_MODELS = ["CNN-LSTM", "CNN-BiLSTM-Attention"]
HYBRID_MODELS = ["TempoBoostNet"]
SEQUENCE_MODELS = DEEP_MODELS + HYBRID_MODELS          # use frame-level sequences (+ auxiliary features)
TREE_MODELS = ["XGBoost", "Random Forest", "Decision Tree"]   # explained with SHAP TreeExplainer

# Default hyperparameters. The values in TUNING_GRIDS below override them during the
# small validation-based search in training.train_classical_model().
XGBOOST_PARAMS = {
    "n_estimators": 500,            # upper limit; the real number is chosen by early stopping
    "max_depth": 4,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "multi:softprob",
    "num_class": NUM_CLASSES,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}
XGBOOST_EARLY_STOPPING_ROUNDS = 30

SVM_PARAMS = {"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": "balanced",
              "probability": True, "random_state": RANDOM_STATE}

RANDOM_FOREST_PARAMS = {"n_estimators": 400, "max_depth": 12, "min_samples_split": 5,
                        "min_samples_leaf": 2, "class_weight": "balanced_subsample",
                        "n_jobs": -1, "random_state": RANDOM_STATE}

LOGISTIC_REGRESSION_PARAMS = {"C": 1.0, "max_iter": 5000, "class_weight": "balanced",
                              "random_state": RANDOM_STATE}

DECISION_TREE_PARAMS = {"max_depth": 6, "min_samples_leaf": 10, "class_weight": "balanced",
                        "random_state": RANDOM_STATE}

# Small hyperparameter grids. Every combination is trained on the TRAINING set and scored
# on the VALIDATION set (Macro-F1); the best one is kept. The test set is never used.
# Stacking is not tuned (it would mean tuning four models at once).
TUNING_GRIDS = {
    "XGBoost": [{"max_depth": 3}, {"max_depth": 4}, {"max_depth": 6}],
    "SVM": [{"C": 0.5}, {"C": 1.0}, {"C": 2.0}, {"C": 5.0}, {"C": 10.0}],
    "Random Forest": [{"max_depth": 8, "min_samples_leaf": 2}, {"max_depth": 12, "min_samples_leaf": 2},
                      {"max_depth": None, "min_samples_leaf": 1}, {"max_depth": None, "min_samples_leaf": 3}],
    "Logistic Regression": [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
    "Decision Tree": [{"max_depth": 4, "min_samples_leaf": 10}, {"max_depth": 6, "min_samples_leaf": 10},
                      {"max_depth": 8, "min_samples_leaf": 5}, {"max_depth": 10, "min_samples_leaf": 5},
                      {"max_depth": None, "min_samples_leaf": 10}],
    "Stacking": [{}],
}

# ---------------------------------------------------------------------------
# TempoBoostNet settings (reference paper, Table 3 and Sections 3.3.5 / 3.4)
# ---------------------------------------------------------------------------
# BiLSTM: 2 layers, 128 hidden units per direction, dropout 0.6, recurrent dropout 0.3,
# L2 kernel regularisation 0.02, Adam (lr 0.001), gradient clipping 1.0, 100 epochs, batch 32
# (the optimiser settings are in training.TEMPOBOOSTNET_TRAINING_CONFIG).
# XGBoost: 500 estimators, maximum depth 6, subsample 0.8, learning rate 0.05.
TEMPOBOOSTNET_ARCHITECTURE = {
    "hidden_units": 128,               # per direction -> 256-dimensional summed representation
    "n_layers": 2,
    "dropout": 0.6,                    # applied to the summed BiLSTM representation (training head)
    # PyTorch's (cuDNN) nn.LSTM has no recurrent_dropout argument (dropout on the h_{t-1} -> h_t
    # connections, as in Keras). A Python time loop over up to 3,001 frames would make training
    # impractically slow, so the paper's 0.3 is applied as dropout BETWEEN the two BiLSTM layers
    # (nn.LSTM(dropout=0.3)). This is an adaptation and NOT equivalent to recurrent dropout.
    "inter_layer_dropout": 0.3,
    "l2_kernel": 0.02,                 # lambda * sum(w^2) over the BiLSTM input (kernel) weights, paper Eq. 12
    "dense_units": 32,                 # Dense(32, swish) "refines the output of the BiLSTM" (Section 3.4)
    "auxiliary_units": 16,             # project adaptation: dense branch for the 24 auxiliary features
    # Representation passed to XGBoost: "sum" = the 256-dimensional temporal sum of the BiLSTM hidden
    # states (Section 3.3.5; default) or "dense" = the 32-unit swish output.
    "xgboost_representation": "sum",
    # Auxiliary features passed to XGBoost next to the temporal representation (project adaptation):
    # "dense" = the learned 16-unit auxiliary representation, "raw" = the 24 scaled auxiliary
    # features, "both" = both.
    "xgboost_auxiliary": "dense",
}
TEMPOBOOSTNET_XGBOOST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "subsample": 0.8,
    "learning_rate": 0.05,
    "objective": "multi:softprob",
    "num_class": NUM_CLASSES,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def model_type(model_name):
    if model_name in CLASSICAL_MODELS:
        return "classical"
    if model_name in DEEP_MODELS:
        return "deep"
    if model_name in HYBRID_MODELS:
        return "hybrid"
    raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------------------------
# Classical models
# ---------------------------------------------------------------------------
def build_xgboost(early_stopping_rounds=None, **overrides):
    params = dict(XGBOOST_PARAMS)
    params.update(overrides)
    if early_stopping_rounds:
        params["early_stopping_rounds"] = early_stopping_rounds
    return XGBClassifier(**params)


def build_svm(**overrides):
    return SVC(**{**SVM_PARAMS, **overrides})


def build_random_forest(**overrides):
    return RandomForestClassifier(**{**RANDOM_FOREST_PARAMS, **overrides})


def build_logistic_regression(**overrides):
    return LogisticRegression(**{**LOGISTIC_REGRESSION_PARAMS, **overrides})


def build_decision_tree(**overrides):
    return DecisionTreeClassifier(**{**DECISION_TREE_PARAMS, **overrides})


def build_stacking_classifier():
    """
    Stacking: XGBoost + SVM + Random Forest (base models) -> Logistic Regression (meta-classifier).

    How leakage is avoided:
      - scikit-learn's StackingClassifier trains the meta-classifier on OUT-OF-FOLD predicted
        probabilities (5-fold stratified cross-validation inside the TRAINING set), so the
        meta-classifier never sees a probability predicted for a sample that the base model
        was fitted on. Afterwards the base models are refitted on the full training set.
        (All three class probabilities of each base model are passed to the meta-classifier.)
      - Imputation and scaling sit inside each base-model pipeline, so they are re-fitted in
        every fold as well.
      - The validation and test sets are not used at all while fitting.
    XGBoost inside the stack uses a fixed number of trees (no early stopping, because the
    validation set must not leak into the cross-validation folds).
    """
    def imputer():
        return ("imputer", SimpleImputer(strategy="median"))

    base_models = [
        ("xgboost", Pipeline([imputer(), ("model", build_xgboost(n_estimators=200))])),
        ("svm", Pipeline([imputer(), ("scaler", StandardScaler()), ("model", build_svm())])),
        ("random_forest", Pipeline([imputer(), ("model", build_random_forest())])),
    ]
    return StackingClassifier(
        estimators=base_models,
        final_estimator=build_logistic_regression(),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        stack_method="predict_proba",
        n_jobs=1,
    )


def build_classical_model(model_name, **params):
    """Build one classical model; params are the hyperparameters chosen from TUNING_GRIDS."""
    builders = {"XGBoost": build_xgboost, "SVM": build_svm, "Random Forest": build_random_forest,
                "Logistic Regression": build_logistic_regression, "Decision Tree": build_decision_tree}
    if model_name == "Stacking":
        return build_stacking_classifier()
    return builders[model_name](**params)


def build_tempoboostnet_xgboost(**overrides):
    """XGBoost stage of TempoBoostNet with the paper's hyperparameters (Table 3)."""
    return XGBClassifier(**{**TEMPOBOOSTNET_XGBOOST_PARAMS, **overrides})


# ---------------------------------------------------------------------------
# Deep learning building blocks
# ---------------------------------------------------------------------------
def lengths_to_mask(lengths, max_length):
    """Boolean mask (batch, time): True for real frames, False for padding."""
    steps = torch.arange(max_length, device=lengths.device)
    return steps.unsqueeze(0) < lengths.unsqueeze(1)


def run_lstm(lstm, x, lengths):
    """Run an LSTM on padded sequences while ignoring the padding (packed sequences).
    The returned outputs are zero at padded positions."""
    packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
    packed_output, (h_n, _) = lstm(packed)
    output, _ = pad_packed_sequence(packed_output, batch_first=True)
    return output, h_n


def masked_mean(hidden_states, lengths):
    """Average of the hidden states over the real (non-padded) time steps."""
    mask = lengths_to_mask(lengths, hidden_states.shape[1]).unsqueeze(-1).float()
    return (hidden_states * mask).sum(dim=1) / lengths.unsqueeze(1).float()


class ConvFrontEnd(nn.Module):
    """
    Two convolution blocks: [Conv1D(kernel 3) -> BatchNorm -> ReLU -> MaxPool(2)] x 2.

    The blocks learn local spectral-temporal patterns and shorten the sequence by a factor
    of 4 (a 30 s recording = 3,001 frames -> about 750 steps). The recurrent layer that
    follows is therefore much faster and easier to train than on all 3,001 frames, while
    the whole recording is still seen (nothing is cut off). Padded positions are set to
    zero after each block so they do not leak into the real frames.
    """

    def __init__(self, n_features, filters=64, kernel_size=3, n_blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList()
        in_channels = n_features
        for _ in range(n_blocks):
            self.blocks.append(nn.Sequential(
                nn.Conv1d(in_channels, filters, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(filters), nn.ReLU()))
            in_channels = filters
        self.pool = nn.MaxPool1d(2)

    def forward(self, x, lengths):
        x = x.transpose(1, 2)                                   # (batch, features, time)
        for block in self.blocks:
            x = block(x)
            x = x * lengths_to_mask(lengths, x.shape[2]).unsqueeze(1).float()   # zero the padding
            x = self.pool(x)
            lengths = torch.clamp(lengths // 2, min=1)
        return x.transpose(1, 2), lengths                       # (batch, time / 4, filters)


class AuxiliaryBranch(nn.Module):
    """
    Small dense branch for the 24 utterance-level auxiliary features (17 prosodic, 5 voice
    quality, age, gender), already median-imputed and standardised with training statistics.
    These are utterance-level values, so they are NOT repeated over the time frames; they enter
    the network only here and are fused with the temporal representation.
    """

    def __init__(self, n_auxiliary, units=32, dropout=0.2, activation=None):
        super().__init__()
        self.output_dim = units if n_auxiliary > 0 else 0
        self.layers = None
        if n_auxiliary > 0:
            self.layers = nn.Sequential(nn.Linear(n_auxiliary, units), activation or nn.ReLU(), nn.Dropout(dropout))

    def forward(self, auxiliary):
        return self.layers(auxiliary)


def _fuse(temporal, auxiliary_branch, auxiliary):
    """Concatenate the temporal representation with the auxiliary representation."""
    if auxiliary_branch.layers is None or auxiliary is None:
        return temporal
    return torch.cat([temporal, auxiliary_branch(auxiliary)], dim=1)


def _classification_head(input_dim, dense_units, dropout):
    """Dropout -> Dense -> ReLU -> Dropout -> NUM_CLASSES logits (softmax gives the class probabilities)."""
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(input_dim, dense_units), nn.ReLU(),
                         nn.Dropout(dropout), nn.Linear(dense_units, NUM_CLASSES))


class CNNLSTM(nn.Module):
    """
    Temporal branch: Conv front end (2 blocks, 64 filters) -> LSTM(64) -> mean over time.
    Auxiliary branch: Dense(32) on the 24 auxiliary features.
    Fusion: concatenate (64 + 32) -> Dropout(0.3) -> Dense(64) -> 3 logits.
    The LSTM outputs are averaged over all real time steps instead of using only the last
    hidden state, so information from the beginning of a 30 s recording is not forgotten.
    """

    def __init__(self, n_features, n_auxiliary=AUXILIARY_FEATURE_COUNT, conv_filters=64, kernel_size=3,
                 lstm_units=64, auxiliary_units=32, dense_units=64, dropout=0.3):
        super().__init__()
        self.front_end = ConvFrontEnd(n_features, conv_filters, kernel_size)
        self.lstm = nn.LSTM(conv_filters, lstm_units, batch_first=True)
        self.auxiliary = AuxiliaryBranch(n_auxiliary, auxiliary_units)
        self.classifier = _classification_head(lstm_units + self.auxiliary.output_dim, dense_units, dropout)

    def forward(self, x, lengths, auxiliary=None):
        x, lengths = self.front_end(x, lengths)
        output, _ = run_lstm(self.lstm, x, lengths)
        fused = _fuse(masked_mean(output, lengths), self.auxiliary, auxiliary)
        return self.classifier(fused)     # (batch, 3) logits; the softmax is applied in the loss


class TemporalAttention(nn.Module):
    """
    Additive attention over time steps:
        score_t = v^T tanh(W h_t + b),  alpha = softmax(score) over real frames,
        context = sum_t alpha_t h_t
    The weights alpha show which parts of the recording the model focused on.
    """

    def __init__(self, input_dim, attention_dim=64):
        super().__init__()
        self.projection = nn.Linear(input_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, hidden_states, mask):
        scores = self.score(torch.tanh(self.projection(hidden_states))).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)
        return context, weights


class CNNBiLSTMAttention(nn.Module):
    """
    Temporal branch: Conv front end (2 blocks, 64 filters) -> BiLSTM(64 per direction) -> Attention.
    Auxiliary branch: Dense(32) on the 24 auxiliary features.
    Fusion: concatenate (128 + 32) -> Dropout(0.4) -> Dense(64) -> 3 logits.
    """

    def __init__(self, n_features, n_auxiliary=AUXILIARY_FEATURE_COUNT, conv_filters=64, kernel_size=3,
                 lstm_units=64, auxiliary_units=32, dense_units=64, dropout=0.4):
        super().__init__()
        self.front_end = ConvFrontEnd(n_features, conv_filters, kernel_size)
        self.bilstm = nn.LSTM(conv_filters, lstm_units, batch_first=True, bidirectional=True)
        self.attention = TemporalAttention(2 * lstm_units)
        self.auxiliary = AuxiliaryBranch(n_auxiliary, auxiliary_units)
        self.classifier = _classification_head(2 * lstm_units + self.auxiliary.output_dim, dense_units, dropout)

    def forward(self, x, lengths, auxiliary=None, return_attention=False):
        x, lengths = self.front_end(x, lengths)
        output, _ = run_lstm(self.bilstm, x, lengths)
        mask = lengths_to_mask(lengths, output.shape[1])
        context, weights = self.attention(output, mask)
        logits = self.classifier(_fuse(context, self.auxiliary, auxiliary))
        return (logits, weights) if return_attention else logits


class TempoBoostNet(nn.Module):
    """
    Neural (BiLSTM) stage of TempoBoostNet - a hybrid BiLSTM -> XGBoost model adapted from
    Kuppusamy & Rajesh, "Alzheimer's detection using audio through deep learning techniques",
    Egyptian Informatics Journal 34 (2026) 100978, Sections 3.3.5 and 3.4, Table 3.

    From the paper:
      - the temporally aligned, z-score standardised frame-level feature sequence (25 ms window,
        10 ms hop) is fed to a stacked BiLSTM with 2 layers and 128 hidden units per direction;
      - the BiLSTM hidden states are SUMMED over the time dimension, giving a fixed-size
        256-dimensional vector (128 forward + 128 backward) - not mean pooling, not the last state;
      - dropout 0.6, L2 kernel regularisation 0.02, a Dense(32, swish) layer refining the BiLSTM
        output, Adam (lr 0.001) with gradient clipping 1.0;
      - instead of a softmax layer, the learned BiLSTM features are classified by XGBoost
        (500 trees, depth 6, subsample 0.8, learning rate 0.05).

    Project adaptations (not from the paper):
      - input = this project's 39 (MFCC or PLP) or 78 (MFCC + PLP) channels per 10 ms frame
        (static + delta + delta-delta); no chroma, spectral contrast, log-Mel or Wav2Vec 2.0;
      - the 24 utterance-level auxiliary features (prosodic, voice quality, age, gender) pass
        through a small dense branch (16 swish units) instead of being repeated over the frames;
      - to train the BiLSTM a TEMPORARY supervised head is used: summed representation ->
        Dropout(0.6) -> Dense(32, swish) -> concatenated with the auxiliary branch -> 3 logits.
        The output layer is removed afterwards; XGBoost receives the 256-d summed representation
        (or the 32-d swish output, TEMPOBOOSTNET_ARCHITECTURE["xgboost_representation"]) together
        with the auxiliary representation;
      - recurrent dropout 0.3 is replaced by inter-layer dropout 0.3 (see TEMPOBOOSTNET_ARCHITECTURE).
    """

    def __init__(self, n_features, n_auxiliary=AUXILIARY_FEATURE_COUNT, hidden_units=128, n_layers=2,
                 dropout=0.6, inter_layer_dropout=0.3, l2_kernel=0.02, dense_units=32, auxiliary_units=16,
                 xgboost_representation="sum", xgboost_auxiliary="dense"):
        super().__init__()
        self.bilstm = nn.LSTM(n_features, hidden_units, num_layers=n_layers, batch_first=True,
                              bidirectional=True, dropout=inter_layer_dropout if n_layers > 1 else 0.0)
        self.l2_kernel = l2_kernel
        self.representation_dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(2 * hidden_units, dense_units)
        self.swish = nn.SiLU()                                  # swish(x) = x * sigmoid(x)
        self.auxiliary = AuxiliaryBranch(n_auxiliary, auxiliary_units, dropout=0.0, activation=nn.SiLU())
        self.output = nn.Linear(dense_units + self.auxiliary.output_dim, NUM_CLASSES)   # temporary training head
        self.xgboost_representation = xgboost_representation
        self.xgboost_auxiliary = xgboost_auxiliary

    def temporal_sum(self, x, lengths):
        """Sum of the top BiLSTM layer's hidden states over all real frames -> (batch, 2 * hidden)."""
        output, _ = run_lstm(self.bilstm, x, lengths)          # padded positions are 0
        return output.sum(dim=1)

    def forward(self, x, lengths, auxiliary=None):
        """Temporary supervised head used ONLY to train the BiLSTM (three logits per recording)."""
        refined = self.swish(self.dense(self.representation_dropout(self.temporal_sum(x, lengths))))
        return self.output(_fuse(refined, self.auxiliary, auxiliary))

    def l2_penalty(self):
        """lambda * sum(w^2) over the BiLSTM input-to-hidden (kernel) weights (paper Eq. 12)."""
        if not self.l2_kernel:
            return None
        squares = [(parameter ** 2).sum() for name, parameter in self.bilstm.named_parameters()
                   if name.startswith("weight_ih")]
        return self.l2_kernel * torch.stack(squares).sum()

    @torch.no_grad()
    def representation(self, x, lengths, auxiliary=None, auxiliary_raw=None):
        """
        Fixed-length representation for the XGBoost stage (the output layer is not used):
        temporal part ("sum": 256-d summed hidden states, "dense": 32-d swish output) followed by
        the auxiliary part ("dense": learned 16-d representation, "raw": the 24 scaled features,
        "both"). Call in eval() mode so dropout is switched off.
        """
        summed = self.temporal_sum(x, lengths)
        parts = [summed if self.xgboost_representation == "sum" else self.swish(self.dense(summed))]
        if auxiliary is not None and self.auxiliary.layers is not None:
            if self.xgboost_auxiliary in ("dense", "both"):
                parts.append(self.auxiliary(auxiliary))
            if self.xgboost_auxiliary in ("raw", "both"):
                parts.append(auxiliary if auxiliary_raw is None else auxiliary_raw)
        return torch.cat(parts, dim=1)

    def representation_names(self, auxiliary_columns=()):
        """Names of the representation columns (for documentation and saved model information)."""
        hidden = self.bilstm.hidden_size
        if self.xgboost_representation == "sum":
            names = [f"bilstm_sum_fwd_{i}" for i in range(hidden)] + [f"bilstm_sum_bwd_{i}" for i in range(hidden)]
        else:
            names = [f"bilstm_dense_{i}" for i in range(self.dense.out_features)]
        if self.auxiliary.layers is not None:
            if self.xgboost_auxiliary in ("dense", "both"):
                names += [f"auxiliary_dense_{i}" for i in range(self.auxiliary.output_dim)]
            if self.xgboost_auxiliary in ("raw", "both"):
                names += [f"auxiliary_raw_{name}" for name in auxiliary_columns]
        return names


def build_deep_model(model_name, n_features, n_auxiliary=AUXILIARY_FEATURE_COUNT, architecture=None):
    """Build a sequence network. architecture: TempoBoostNet settings (default TEMPOBOOSTNET_ARCHITECTURE)."""
    if model_name == "CNN-LSTM":
        return CNNLSTM(n_features, n_auxiliary)
    if model_name == "CNN-BiLSTM-Attention":
        return CNNBiLSTMAttention(n_features, n_auxiliary)
    if model_name == "TempoBoostNet":
        return TempoBoostNet(n_features, n_auxiliary, **(architecture or TEMPOBOOSTNET_ARCHITECTURE))
    raise ValueError(f"{model_name} is not a sequence model")
