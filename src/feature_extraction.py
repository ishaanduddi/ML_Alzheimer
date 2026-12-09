# feature_extraction.py
# Extracts acoustic features from every recording and caches them on disk.
#
#   MFCC     - 13 coefficients (librosa) -> mean + std = 26 utterance features
#   PLP      - 13 coefficients (NumPy implementation of Hermansky's 1990 PLP)
#              -> mean + std = 26 utterance features
#   Prosodic - pitch, energy, pauses, durations, speaking and articulation rate (17)
#   Voice quality - jitter, shimmer, HNR via Parselmouth/Praat (5)
#
#   Delta / delta-delta - first- and second-order temporal derivatives of the frame-level
#            MFCC and PLP sequences -> mean + std = 26 + 26 per stream
#
# The three feature sets (versioned cache files; old static-only caches such as
# features_mfcc.csv / sequences_mfcc.npz are never read):
#   FS-A MFCC     : MFCC static + delta + delta-delta (78) + prosodic (17) + voice quality (5)
#                   -> features/features_mfcc_dynamic.csv      (100 cached columns)
#   FS-B PLP      : PLP static + delta + delta-delta (78) + prosodic + voice quality
#                   -> features/features_plp_dynamic.csv       (100 cached columns)
#   FS-C MFCC+PLP : both (156) + prosodic + voice quality
#                   -> features/features_mfcc_plp_dynamic.csv  (178 cached columns)
#   sequences     : features/sequences_mfcc_dynamic.npz, sequences_plp_dynamic.npz
#                   (39 channels each = 13 static | 13 delta | 13 delta-delta)
#   report        : features/extraction_report_dynamic.json (carries CACHE_VERSION and the delta window)
# The combined sequences (78 channels) are built by concatenating the two parts along the
# channel axis when they are loaded. Age and gender (the remaining 2 of the 24 auxiliary
# features) are added later from the metadata (training.build_tabular_dataset); diagnosis,
# UID and split are never stored as features. The features do not depend on the class labels,
# so the binary relabelling does not require a new extraction.
#
# How the derivatives are computed
#   - Always from the FRAME-LEVEL coefficient sequence (never from utterance statistics), with
#     librosa.feature.delta (Savitzky-Golay derivative over a 9-frame = 90 ms window).
#   - Utterance statistics: the speech mask is applied exactly as for the static statistics,
#     and the derivatives are computed separately inside every run of consecutive speech
#     frames, so the jump between speech and muted silence never produces a large artificial
#     delta value. Only speech frames enter the mean / std.
#   - Sequences for the deep models keep the full timeline (like the static sequences), so
#     their derivatives are computed over the whole sequence.
#   - Short runs use a smaller odd window (minimum 3 frames); runs of 1-2 frames get 0.
#   - NaN / infinite coefficients are replaced by that coefficient's median before differencing.

import pickle
import re

import librosa
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from tqdm.auto import tqdm

from audio_preprocessing import _find_runs, preprocess_audio
from utils import (CACHED_FEATURE_COUNTS, FEATURE_SET_SLUGS, FEATURE_SETS, MODEL_INPUT_COUNTS,
                   N_CEPSTRAL_COEFFICIENTS, SEQUENCE_DIMS, SEQUENCE_PART_DIMS, SEQUENCE_PARTS,
                   SHARED_GROUP_SIZES, SHARED_GROUPS, SPECTRAL_FEATURE_COUNTS, SPECTRAL_GROUPS,
                   load_json, save_json)

try:
    import parselmouth
    from parselmouth.praat import call
except ImportError as error:
    raise ImportError(
        "Parselmouth is required for pitch, jitter, shimmer and HNR.\n"
        "Install it with:  pip install praat-parselmouth") from error

FEATURE_CONFIG = {
    "sample_rate": 16000,
    # MFCC (and the shared STFT framing used by PLP: 25 ms Hann window, 10 ms hop)
    "n_mfcc": 13,
    "n_fft": 512,
    "hop_length": 160,
    "win_length": 400,
    "window": "hann",
    "n_mels": 40,
    # PLP
    "n_plp": 13,
    "plp_lpc_order": 12,
    "plp_compression": 0.33,             # intensity-loudness power law (cube root)
    # Prosody / voice quality
    "pitch_floor_hz": 75.0,
    "pitch_ceiling_hz": 500.0,
    "min_pause_seconds": 0.25,
    "syllable_peak_prominence_db": 2.0,
    "syllable_min_distance_s": 0.10,
    "syllable_threshold_below_max_db": 25.0,
    # Utterance-level MFCC/PLP statistics are computed over detected speech frames only,
    # so long pauses do not dominate the spectral averages (pauses are measured separately).
    "spectral_stats_on_speech_frames": True,
    # Delta / delta-delta: window (in frames, odd) of librosa.feature.delta.
    "delta_width": 9,
}

# Version of the feature cache. Bump it whenever the extracted features change, so an older
# cache is detected as stale and re-extracted instead of being silently reused. "dynamic-v1"
# caches (static + delta + delta-delta, 9-frame window) contain exactly the three feature sets
# used now, so they are reused; static-only caches (no version, other file names) never are.
CACHE_VERSION = "dynamic-v1"
DYNAMIC_CACHE_VERSION = CACHE_VERSION   # name used by the previous project version
# Statistics are computed over speech frames only when at least this many frames are speech.
MIN_SPEECH_FRAMES_FOR_STATS = 10

if FEATURE_CONFIG["n_mfcc"] != N_CEPSTRAL_COEFFICIENTS or FEATURE_CONFIG["n_plp"] != N_CEPSTRAL_COEFFICIENTS:
    raise ValueError("FEATURE_CONFIG n_mfcc / n_plp must match utils.N_CEPSTRAL_COEFFICIENTS.")

# Regular expressions that assign every utterance-level column to one group.
FEATURE_GROUP_PATTERNS = {
    "mfcc": r"^mfcc_\d+_(mean|std)$",
    "mfcc_delta": r"^mfcc_delta_\d+_(mean|std)$",
    "mfcc_delta2": r"^mfcc_delta2_\d+_(mean|std)$",
    "plp": r"^plp_\d+_(mean|std)$",
    "plp_delta": r"^plp_delta_\d+_(mean|std)$",
    "plp_delta2": r"^plp_delta2_\d+_(mean|std)$",
    "prosodic": r"^pros_",
    "voice_quality": r"^vq_",
}
# Groups whose counts are reported in the extraction report.
REPORTED_GROUPS = ["mfcc", "mfcc_delta", "mfcc_delta2", "plp", "plp_delta", "plp_delta2", "prosodic", "voice_quality"]

PROSODIC_FEATURES = [
    "pros_pitch_mean", "pros_pitch_std", "pros_pitch_min", "pros_pitch_max",
    "pros_energy_mean_db", "pros_energy_std_db",
    "pros_pause_count", "pros_pause_total_s", "pros_pause_mean_s", "pros_pause_std_s",
    "pros_pause_max_s", "pros_pause_rate_per_min",
    "pros_speech_duration_s", "pros_total_duration_s", "pros_speech_to_pause_ratio",
    "pros_speaking_rate", "pros_articulation_rate",
]
VOICE_QUALITY_FEATURES = ["vq_jitter_local", "vq_jitter_rap", "vq_shimmer_local",
                          "vq_shimmer_apq3", "vq_hnr_db"]


def get_feature_config(overrides=None):
    config = dict(FEATURE_CONFIG)
    if overrides:
        config.update(overrides)
    return config


# ---------------------------------------------------------------------------
# MFCC
# ---------------------------------------------------------------------------
def compute_mfcc(signal, sample_rate, config):
    """Frame-level MFCCs, shape (frames, n_mfcc)."""
    mfcc = librosa.feature.mfcc(
        y=signal, sr=sample_rate, n_mfcc=config["n_mfcc"], n_fft=config["n_fft"],
        hop_length=config["hop_length"], win_length=config["win_length"],
        window=config["window"], n_mels=config["n_mels"])
    return mfcc.T.astype(np.float32)


# ---------------------------------------------------------------------------
# PLP (Hermansky, 1990) - implemented with NumPy so no extra library is needed.
# Steps: power spectrum -> Bark critical-band filters -> equal-loudness
# pre-emphasis -> cube-root intensity-loudness compression -> inverse DFT
# (autocorrelation) -> LPC (Levinson-Durbin) -> cepstral coefficients.
# ---------------------------------------------------------------------------
def hz_to_bark(frequency_hz):
    return 6.0 * np.arcsinh(frequency_hz / 600.0)


def bark_to_hz(bark):
    return 600.0 * np.sinh(bark / 6.0)


def bark_filterbank(sample_rate, n_fft):
    """Critical-band filters spaced 1 Bark apart (same shape as the rastamat reference code)."""
    fft_barks = hz_to_bark(np.linspace(0, sample_rate / 2, n_fft // 2 + 1))
    nyquist_bark = hz_to_bark(sample_rate / 2)
    n_bands = int(np.ceil(nyquist_bark)) + 1
    centre_barks = np.linspace(0, nyquist_bark, n_bands)

    weights = np.zeros((n_bands, len(fft_barks)))
    for band, centre in enumerate(centre_barks):
        below = fft_barks - centre - 0.5
        above = fft_barks - centre + 0.5
        # +10 dB/Bark rising slope, flat top of 1 Bark, -25 dB/Bark falling slope
        weights[band] = 10.0 ** np.minimum(0.0, np.minimum(above, -2.5 * below))
    return weights, bark_to_hz(centre_barks)


def equal_loudness_weights(frequency_hz):
    """Approximation of the 40 dB equal-loudness curve used by PLP."""
    f_squared = frequency_hz ** 2
    return ((f_squared / (f_squared + 1.6e5)) ** 2) * ((f_squared + 1.44e6) / (f_squared + 9.61e6))


def levinson_durbin(autocorrelation, order):
    """
    Solve for LPC coefficients for all frames at once.
    autocorrelation: (order + 1, frames). Returns (lpc (order + 1, frames) with lpc[0] = 1,
    prediction error (frames,)).
    """
    n_frames = autocorrelation.shape[1]
    lpc = np.zeros((order + 1, n_frames))
    lpc[0] = 1.0
    error = autocorrelation[0].copy()
    for i in range(1, order + 1):
        accumulator = autocorrelation[i] + np.sum(lpc[1:i] * autocorrelation[i - 1:0:-1], axis=0)
        reflection = -accumulator / np.maximum(error, 1e-12)
        previous = lpc.copy()
        lpc[1:i] = previous[1:i] + reflection * previous[i - 1:0:-1]
        lpc[i] = reflection
        error = np.maximum(error * (1.0 - reflection ** 2), 1e-12)
    return lpc, error


def lpc_to_cepstrum(lpc, error, n_ceps):
    """Standard recursion from all-pole (LPC) coefficients to cepstral coefficients."""
    order = lpc.shape[0] - 1
    cepstrum = np.zeros((n_ceps, lpc.shape[1]))
    cepstrum[0] = np.log(error)
    for n in range(1, n_ceps):
        a_n = lpc[n] if n <= order else 0.0
        accumulator = np.zeros(lpc.shape[1])
        for k in range(1, n):
            if n - k <= order:
                accumulator += k * cepstrum[k] * lpc[n - k]
        cepstrum[n] = -a_n - accumulator / n
    return cepstrum


def compute_plp(signal, sample_rate, config):
    """Frame-level PLP cepstral coefficients, shape (frames, n_plp). Same framing as MFCC."""
    stft = librosa.stft(signal, n_fft=config["n_fft"], hop_length=config["hop_length"],
                        win_length=config["win_length"], window=config["window"])
    power = np.abs(stft) ** 2

    filterbank, centre_hz = bark_filterbank(sample_rate, config["n_fft"])
    bands = filterbank @ power
    bands = bands * equal_loudness_weights(centre_hz)[:, None]
    bands = np.power(bands + 1e-10, config["plp_compression"])
    # The first and last bands fall outside the useful range, so they copy their neighbours.
    bands[0] = bands[1]
    bands[-1] = bands[-2]

    # The inverse DFT of a power spectrum is the autocorrelation function.
    order = config["plp_lpc_order"]
    autocorrelation = np.fft.irfft(bands, axis=0)[:order + 1]
    lpc, error = levinson_durbin(autocorrelation, order)
    cepstrum = lpc_to_cepstrum(lpc, error, config["n_plp"])
    return cepstrum.T.astype(np.float32)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def frame_level_mask(speech_mask, mask_hop_seconds, n_frames, hop_length, sample_rate):
    """Map the preprocessing speech mask onto STFT frames (aligned by time)."""
    frame_times = np.arange(n_frames) * hop_length / sample_rate
    index = np.floor(frame_times / mask_hop_seconds + 1e-6).astype(int)
    return speech_mask[np.clip(index, 0, len(speech_mask) - 1)]


def summarise_frames(frames, prefix, frame_mask=None):
    """Mean and standard deviation of each coefficient -> 2 x n_coefficients features."""
    if frame_mask is not None and frame_mask.sum() >= MIN_SPEECH_FRAMES_FOR_STATS:
        frames = frames[frame_mask]
    features = {}
    for i in range(frames.shape[1]):
        values = frames[:, i]
        features[f"{prefix}_{i}_mean"] = float(np.mean(values)) if len(values) else np.nan
        features[f"{prefix}_{i}_std"] = float(np.std(values)) if len(values) else np.nan
    return features


# ---------------------------------------------------------------------------
# Delta and delta-delta coefficients
# ---------------------------------------------------------------------------
def clean_frames(frames):
    """Replace NaN / infinite values with the median of that coefficient's finite values (0 if none)."""
    frames = np.asarray(frames, dtype=np.float32)
    invalid = ~np.isfinite(frames)
    if not invalid.any():
        return frames
    frames = frames.copy()
    for column in np.flatnonzero(invalid.any(axis=0)):
        finite = frames[~invalid[:, column], column]
        frames[invalid[:, column], column] = np.median(finite) if finite.size else 0.0
    return frames


def compute_deltas(frames, width=9):
    """
    First- and second-order temporal derivatives of a frame matrix (frames, coefficients),
    computed along the time axis with librosa.feature.delta.
    Short sequences: the window is reduced to the largest odd number <= the number of frames
    (minimum 3); with fewer than 3 frames no derivative can be estimated and 0 is returned.
    """
    frames = np.asarray(frames, dtype=np.float32)
    n_frames = len(frames)
    if n_frames < 3:
        zeros = np.zeros_like(frames)
        return zeros, zeros.copy()
    width = min(int(width), n_frames if n_frames % 2 == 1 else n_frames - 1)
    width = max(3, width - (1 - width % 2))          # keep the window odd and >= 3
    delta = librosa.feature.delta(frames, width=width, order=1, axis=0, mode="interp")
    delta2 = librosa.feature.delta(frames, width=width, order=2, axis=0, mode="interp")
    return delta.astype(np.float32), delta2.astype(np.float32)


def add_dynamic_coefficients(frames, frame_mask=None, width=9):
    """
    (frames, n) static coefficients -> (frames, 3n) = [static | delta | delta-delta].
    frame_mask=None : derivatives over the whole sequence (deep-learning sequences).
    frame_mask given: derivatives computed separately inside every run of consecutive frames with
                      the same mask value, so no derivative crosses a speech/silence boundary.
    """
    frames = clean_frames(frames)
    delta = np.zeros_like(frames)
    delta2 = np.zeros_like(frames)
    if frame_mask is None:
        runs = [(0, len(frames))]
    else:
        runs = [(start, end) for start, end, _ in _find_runs(np.asarray(frame_mask, dtype=bool))]
    for start, end in runs:
        delta[start:end], delta2[start:end] = compute_deltas(frames[start:end], width)
    return np.concatenate([frames, delta, delta2], axis=1).astype(np.float32)


def dynamic_sequence(static_sequence, width=None):
    """39-channel frame sequence (static | delta | delta-delta) for the deep models."""
    width = FEATURE_CONFIG["delta_width"] if width is None else width
    return add_dynamic_coefficients(static_sequence, frame_mask=None, width=width)


def summarise_dynamic_frames(frames, prefix, frame_mask=None, width=9):
    """
    Mean and std of the delta and delta-delta coefficients over speech frames
    -> 2 x 13 (delta) + 2 x 13 (delta-delta) = 52 features named <prefix>_delta_<i>_<stat> and
    <prefix>_delta2_<i>_<stat>. (The 26 static statistics come from summarise_frames.)
    The same speech-frame rule as for the static statistics is used: speech frames only when
    there are at least MIN_SPEECH_FRAMES_FOR_STATS of them, otherwise all frames.
    """
    n_coefficients = frames.shape[1]
    use_mask = frame_mask is not None and frame_mask.sum() >= MIN_SPEECH_FRAMES_FOR_STATS
    dynamic = add_dynamic_coefficients(frames, frame_mask if use_mask else None, width)
    selected = dynamic[frame_mask] if use_mask else dynamic
    features = {}
    for block, suffix in [(1, "_delta"), (2, "_delta2")]:
        columns = slice(block * n_coefficients, (block + 1) * n_coefficients)
        features.update(summarise_frames(selected[:, columns], f"{prefix}{suffix}"))
    return features


def _safe_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return value if np.isfinite(value) else np.nan


def frame_energy_db(signal, config):
    rms = librosa.feature.rms(y=signal, frame_length=config["win_length"], hop_length=config["hop_length"])[0]
    return 20 * np.log10(rms + 1e-10)


# ---------------------------------------------------------------------------
# Prosodic features
# ---------------------------------------------------------------------------
def extract_pitch(signal, sample_rate, config):
    """F0 contour (Hz, 0 = unvoiced) with a 10 ms step using Praat's autocorrelation method."""
    sound = parselmouth.Sound(signal.astype(np.float64), sampling_frequency=sample_rate)
    pitch = sound.to_pitch(time_step=0.01, pitch_floor=config["pitch_floor_hz"],
                           pitch_ceiling=config["pitch_ceiling_hz"])
    return pitch.selected_array["frequency"], pitch.xs()


def compute_pitch_features(f0):
    voiced = f0[f0 > 0]
    if len(voiced) < 3:
        return {name: np.nan for name in PROSODIC_FEATURES[:4]}
    return {"pros_pitch_mean": float(voiced.mean()), "pros_pitch_std": float(voiced.std()),
            "pros_pitch_min": float(voiced.min()), "pros_pitch_max": float(voiced.max())}


def compute_energy_features(energy_db, speech_frames):
    values = energy_db[speech_frames] if speech_frames.sum() >= 3 else energy_db
    return {"pros_energy_mean_db": float(values.mean()), "pros_energy_std_db": float(values.std())}


def compute_pause_features(speech_mask, hop_seconds, min_pause_seconds, total_duration):
    """
    Pauses are silent stretches between the first and last speech region that last at
    least min_pause_seconds. Leading and trailing silence are not counted as pauses.
    """
    speech_duration = float(speech_mask.sum() * hop_seconds)
    speech_index = np.flatnonzero(speech_mask)
    pauses = []
    if len(speech_index) > 0:
        first, last = speech_index[0], speech_index[-1]
        for start, end, is_speech in _find_runs(speech_mask):
            duration = (end - start) * hop_seconds
            if not is_speech and start > first and end <= last and duration >= min_pause_seconds:
                pauses.append(duration)
    pauses = np.array(pauses)
    total_pause = float(pauses.sum()) if len(pauses) else 0.0
    return {
        "pros_pause_count": float(len(pauses)),
        "pros_pause_total_s": total_pause,
        "pros_pause_mean_s": float(pauses.mean()) if len(pauses) else 0.0,
        "pros_pause_std_s": float(pauses.std()) if len(pauses) else 0.0,
        "pros_pause_max_s": float(pauses.max()) if len(pauses) else 0.0,
        "pros_pause_rate_per_min": len(pauses) / (total_duration / 60.0),
        "pros_speech_duration_s": speech_duration,
        "pros_total_duration_s": float(total_duration),
        # If no pause is found the pause time is set to one 10 ms frame to avoid division by zero.
        "pros_speech_to_pause_ratio": speech_duration / max(total_pause, hop_seconds),
    }


def estimate_syllable_count(energy_db, speech_frames, f0, f0_times, config):
    """
    Syllable nuclei = peaks in the smoothed energy contour that are prominent (>= 2 dB),
    loud enough, inside detected speech and voiced (simplified de Jong & Wempe, 2009).
    """
    if len(f0) == 0:
        return np.nan  # pitch tracking failed -> rates are unknown (imputed later)
    if len(energy_db) < 5:
        return 0
    smoothed = np.convolve(energy_db, np.ones(5) / 5, mode="same")
    threshold = max(np.median(smoothed), smoothed.max() - config["syllable_threshold_below_max_db"])
    frames_per_second = config["sample_rate"] / config["hop_length"]
    min_distance = max(1, int(config["syllable_min_distance_s"] * frames_per_second))
    peaks, _ = find_peaks(smoothed, height=threshold, prominence=config["syllable_peak_prominence_db"],
                          distance=min_distance)
    if len(peaks) == 0:
        return 0
    peak_times = peaks / frames_per_second
    pitch_index = np.clip(np.searchsorted(f0_times, peak_times), 0, len(f0) - 1)
    is_voiced = f0[pitch_index] > 0
    in_speech = speech_frames[np.clip(peaks, 0, len(speech_frames) - 1)]
    return int(np.sum(is_voiced & in_speech))


def extract_prosodic_features(enhanced, sample_rate, preprocessed, config):
    total_duration = len(enhanced) / sample_rate
    energy_db = frame_energy_db(enhanced, config)
    speech_frames = frame_level_mask(preprocessed["speech_mask"], preprocessed["mask_hop_seconds"],
                                     len(energy_db), config["hop_length"], sample_rate)
    features = {}
    try:
        f0, f0_times = extract_pitch(enhanced, sample_rate, config)
    except Exception:
        f0, f0_times = np.array([]), np.array([])
    features.update(compute_pitch_features(f0))
    features.update(compute_energy_features(energy_db, speech_frames))
    features.update(compute_pause_features(preprocessed["speech_mask"], preprocessed["mask_hop_seconds"],
                                           config["min_pause_seconds"], total_duration))

    syllables = estimate_syllable_count(energy_db, speech_frames, f0, f0_times, config)
    speech_duration = features["pros_speech_duration_s"]
    # Speaking rate includes pauses; articulation rate only counts time spent speaking.
    features["pros_speaking_rate"] = syllables / total_duration
    features["pros_articulation_rate"] = syllables / speech_duration if speech_duration > 0 else np.nan
    return features


# ---------------------------------------------------------------------------
# Voice quality features (Praat via Parselmouth)
# ---------------------------------------------------------------------------
def extract_voice_quality_features(signal, sample_rate, config):
    """Jitter, shimmer and HNR. Returns NaN values when the recording has too little voicing."""
    features = {name: np.nan for name in VOICE_QUALITY_FEATURES}
    try:
        sound = parselmouth.Sound(signal.astype(np.float64), sampling_frequency=sample_rate)
        floor, ceiling = config["pitch_floor_hz"], config["pitch_ceiling_hz"]
        point_process = call(sound, "To PointProcess (periodic, cc)", floor, ceiling)
        if call(point_process, "Get number of points") >= 3:
            features["vq_jitter_local"] = _safe_float(
                call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
            features["vq_jitter_rap"] = _safe_float(
                call(point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3))
            features["vq_shimmer_local"] = _safe_float(
                call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
            features["vq_shimmer_apq3"] = _safe_float(
                call([sound, point_process], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        harmonicity = call(sound, "To Harmonicity (cc)", 0.01, floor, 0.1, 1.0)
        hnr_values = harmonicity.values[harmonicity.values != -200]  # -200 marks unvoiced frames
        if hnr_values.size > 0:
            features["vq_hnr_db"] = _safe_float(np.mean(hnr_values))
    except Exception:
        pass  # failed measurements stay NaN and are imputed (training medians) before modelling
    return features


# ---------------------------------------------------------------------------
# One recording
# ---------------------------------------------------------------------------
def extract_features_from_audio(audio_path, preprocessing_config=None, feature_config=None, preprocessed=None):
    """
    Preprocess one recording and extract every feature.
    Returns (utterance_features: dict, mfcc_sequence: (T, 13), plp_sequence: (T, 13)).
    utterance_features contains the static AND the dynamic (delta, delta-delta) statistics;
    each feature set later selects its own columns. The returned sequences are the STATIC
    13-coefficient sequences; the 39-channel dynamic sequences are derived from them with
    dynamic_sequence() (no speech mask is needed for the sequences).
    MFCC/PLP use the cleaned waveform (silence muted, timing kept); prosodic and voice-quality
    measures use the enhanced waveform because Praat needs a continuous signal.
    """
    config = get_feature_config(feature_config)
    if preprocessed is None:
        preprocessed = preprocess_audio(audio_path, preprocessing_config)
    sr = preprocessed["sample_rate"]
    cleaned, enhanced = preprocessed["cleaned"], preprocessed["enhanced"]

    mfcc_sequence = compute_mfcc(cleaned, sr, config)
    plp_sequence = compute_plp(cleaned, sr, config)
    n_frames = min(len(mfcc_sequence), len(plp_sequence))
    mfcc_sequence, plp_sequence = mfcc_sequence[:n_frames], plp_sequence[:n_frames]

    speech_frames = frame_level_mask(preprocessed["speech_mask"], preprocessed["mask_hop_seconds"],
                                     n_frames, config["hop_length"], sr)
    stats_mask = speech_frames if config["spectral_stats_on_speech_frames"] else None

    features = {}
    features.update(summarise_frames(mfcc_sequence, "mfcc", stats_mask))
    features.update(summarise_frames(plp_sequence, "plp", stats_mask))
    # Delta and delta-delta statistics from the same frame-level sequences and speech mask.
    features.update(summarise_dynamic_frames(mfcc_sequence, "mfcc", stats_mask, config["delta_width"]))
    features.update(summarise_dynamic_frames(plp_sequence, "plp", stats_mask, config["delta_width"]))
    features.update(extract_prosodic_features(enhanced, sr, preprocessed, config))
    features.update(extract_voice_quality_features(enhanced, sr, config))
    features = {name: _safe_float(value) for name, value in features.items()}
    return features, mfcc_sequence, plp_sequence



# ---------------------------------------------------------------------------
# Cache files, feature groups and cache validation
# ---------------------------------------------------------------------------
def _feature_file(paths, feature_set):
    return paths.features_dir / f"features_{FEATURE_SET_SLUGS[feature_set]}.csv"


def _sequence_file(paths, part):
    return paths.features_dir / f"sequences_{part}.npz"


def _report_file(paths):
    """extraction_report_dynamic.json - the report of the versioned cache (never the old static report)."""
    return paths.features_dir / "extraction_report_dynamic.json"


def _progress_file(paths):
    return paths.features_dir / "_extraction_progress.pkl"


def cache_files(paths):
    """Every file that belongs to the feature cache of the three feature sets."""
    files = [_feature_file(paths, fs) for fs in FEATURE_SETS]
    parts = sorted({part for fs in FEATURE_SETS for part in SEQUENCE_PARTS[fs]})
    files += [_sequence_file(paths, part) for part in parts]
    return files + [_report_file(paths)]


def feature_columns_by_group(columns):
    """
    Assign every utterance-level column to its group: mfcc / mfcc_delta / mfcc_delta2,
    plp / plp_delta / plp_delta2, prosodic, voice_quality (the column order is kept).
    """
    return {group: [c for c in columns if re.match(pattern, c)]
            for group, pattern in FEATURE_GROUP_PATTERNS.items()}


def columns_for_feature_set(columns, feature_set):
    """Cached columns of one feature set in a fixed order: spectral groups, prosodic, voice quality."""
    groups = feature_columns_by_group(columns)
    ordered = []
    for group in SPECTRAL_GROUPS[feature_set] + SHARED_GROUPS:
        ordered += groups[group]
    return ordered


def feature_set_column_problems(feature_set, columns):
    """
    Reasons why the columns of a cached CSV do not match the definition of feature_set
    (empty list = everything is correct). For example, an old static-only file has no delta
    columns, so it can never be accepted as one of the three feature sets.
    """
    columns = list(columns)
    problems = []
    if "uid" not in columns:
        problems.append("no 'uid' column")
    if len(columns) != len(set(columns)):
        problems.append("duplicated column names")
    groups = feature_columns_by_group(columns)
    expected_spectral = set(SPECTRAL_GROUPS[feature_set])
    for group in FEATURE_GROUP_PATTERNS:
        if group in expected_spectral:
            expected = 2 * N_CEPSTRAL_COEFFICIENTS
        else:
            expected = SHARED_GROUP_SIZES.get(group, 0)
        if len(groups[group]) != expected:
            problems.append(f"{group}: {len(groups[group])} columns (expected {expected})")
    n_cached = len([c for c in columns if c != "uid"])
    n_grouped = sum(len(group_columns) for group_columns in groups.values())
    if n_cached != n_grouped:
        problems.append(f"{n_cached - n_grouped} columns do not belong to any feature group")
    if not problems and n_cached != CACHED_FEATURE_COUNTS[feature_set]:
        problems.append(f"{n_cached} cached columns (expected {CACHED_FEATURE_COUNTS[feature_set]})")
    return problems


def _report_problem(paths, config=None):
    """None if the extraction report matches the current code version, otherwise the reason."""
    config = config or FEATURE_CONFIG
    report = load_json(_report_file(paths))
    if report is None:
        return f"{_report_file(paths).name} not found"
    if report.get("cache_version") != CACHE_VERSION:
        return f"cache version {report.get('cache_version')!r} does not match the code ({CACHE_VERSION!r})"
    if report.get("delta_width") != config["delta_width"]:
        return f"delta window {report.get('delta_width')} does not match FEATURE_CONFIG ({config['delta_width']})"
    return None


def validate_feature_cache(paths, config=None):
    """
    Returns (is_valid, reason). The cache is valid when all its files exist, the report carries
    the current CACHE_VERSION and delta window, and the CSV columns match the feature-set definitions.
    """
    missing = [f.name for f in cache_files(paths) if not f.exists()]
    if missing:
        return False, "missing files: " + ", ".join(missing)
    problem = _report_problem(paths, config)
    if problem:
        return False, problem
    for feature_set in FEATURE_SETS:
        header = pd.read_csv(_feature_file(paths, feature_set), nrows=0).columns
        problems = feature_set_column_problems(feature_set, header)
        if problems:
            return False, f"{_feature_file(paths, feature_set).name}: " + "; ".join(problems)
    return True, "valid"


def feature_cache_exists(paths):
    return validate_feature_cache(paths)[0]


# ---------------------------------------------------------------------------
# Whole dataset (with caching and resume support)
# ---------------------------------------------------------------------------
def extract_all_features(split_table, paths, preprocessing_config=None, feature_config=None,
                         force=False, checkpoint_every=200):
    """
    Extract features for every recording in split_table and cache the results.
    A valid cache is reused (force=True re-extracts). Progress is checkpointed so an interrupted
    Colab session can resume. Returns the extraction report.
    """
    config = get_feature_config(feature_config)
    paths.features_dir.mkdir(parents=True, exist_ok=True)

    valid, reason = validate_feature_cache(paths, config)
    if valid and not force:
        print("Cached features found and validated (version, delta window and columns) - skipping extraction "
              "(use force=True to re-extract).")
        return load_extraction_report(paths)
    print(f"Features will be extracted ({'force=True' if force else reason}).")

    progress_file = _progress_file(paths)
    state = None
    if progress_file.exists() and not force:
        with open(progress_file, "rb") as file:
            state = pickle.load(file)
        if state.get("cache_version") != CACHE_VERSION:
            print("Ignoring a checkpoint that belongs to a different extraction run.")
            state = None
        else:
            print(f"Resuming extraction: {len(state['rows'])} recordings already processed.")
    if state is None:
        state = {"cache_version": CACHE_VERSION, "rows": [], "mfcc": {}, "plp": {}, "failed": {}}

    finished = {row["uid"] for row in state["rows"]} | set(state["failed"])
    remaining = split_table[~split_table["uid"].isin(finished)]

    for count, row in enumerate(tqdm(remaining.itertuples(index=False), total=len(remaining),
                                     desc="Extracting features"), start=1):
        try:
            if not isinstance(row.audio_path, str):
                raise FileNotFoundError("audio file not found")
            features, mfcc_sequence, plp_sequence = extract_features_from_audio(
                row.audio_path, preprocessing_config, config)
            state["rows"].append({"uid": row.uid, **features})
            state["mfcc"][row.uid] = mfcc_sequence      # static sequences; the 39-channel ones are derived when saving
            state["plp"][row.uid] = plp_sequence
        except Exception as error:
            state["failed"][row.uid] = str(error)
            print(f"  Failed: {row.uid} - {error}")
        if count % checkpoint_every == 0:
            with open(progress_file, "wb") as file:
                pickle.dump(state, file)

    report = save_feature_cache(state, paths, config)
    progress_file.unlink(missing_ok=True)
    return report


def save_feature_cache(state, paths, config=None):
    """Write the three CSV files, the two 39-channel sequence NPZ files and the report."""
    config = config or FEATURE_CONFIG
    all_features = pd.DataFrame(state["rows"])
    if all_features.empty:
        raise RuntimeError("No recording was processed successfully - nothing to save.")
    if all_features["uid"].duplicated().any():
        raise ValueError("The extracted feature table contains duplicated UIDs.")

    columns_per_set = {fs: columns_for_feature_set(all_features.columns, fs) for fs in FEATURE_SETS}
    for feature_set, columns in columns_per_set.items():
        problems = feature_set_column_problems(feature_set, ["uid"] + columns)
        if problems:
            raise ValueError(f"{feature_set}: extracted columns do not match the definition: {problems}")
        all_features[["uid"] + columns].to_csv(_feature_file(paths, feature_set), index=False)

    # 39-channel sequences (static | delta | delta-delta), derived one stream at a time (saves memory).
    for stream in ["mfcc", "plp"]:
        sequences = {uid: dynamic_sequence(sequence, config["delta_width"])
                     for uid, sequence in state[stream].items()}
        np.savez_compressed(_sequence_file(paths, f"{stream}_dynamic"), **sequences)
        del sequences

    groups = feature_columns_by_group(all_features.columns)
    used_columns = sorted({c for columns in columns_per_set.values() for c in columns})
    frame_counts = np.array([len(seq) for seq in state["mfcc"].values()]) if state["mfcc"] else np.array([0])
    report = {
        "cache_type": "dynamic",
        "cache_version": CACHE_VERSION,
        "delta_width": config["delta_width"],
        "recordings_processed": len(state["rows"]),
        "failed_extractions": len(state["failed"]),
        "failed_uids": state["failed"],
        "feature_counts": {group: len(groups[group]) for group in REPORTED_GROUPS},
        "spectral_features_per_set": {fs: SPECTRAL_FEATURE_COUNTS[fs] for fs in FEATURE_SETS},
        "total_features_per_set": {fs: len(cols) for fs, cols in columns_per_set.items()},
        "demographic_features_added_at_training": ["demo_age", "demo_gender_female"],
        "missing_values_per_set": {fs: int(all_features[cols].isna().sum().sum())
                                   for fs, cols in columns_per_set.items()},
        "missing_values_per_column": {c: int(n) for c, n in all_features[used_columns].isna().sum().items()
                                      if n > 0},
        "sequence_frames": {"min": int(frame_counts.min()), "median": float(np.median(frame_counts)),
                            "max": int(frame_counts.max())},
        "sequence_feature_dims": {fs: SEQUENCE_DIMS[fs] for fs in FEATURE_SETS},
        "cache_files": [f.name for f in cache_files(paths)],
    }
    save_json(report, _report_file(paths))
    print_extraction_report(report)
    return report


def load_extraction_report(paths):
    """Extraction report of the feature cache (extraction_report_dynamic.json)."""
    report = load_json(_report_file(paths))
    if report is None:
        raise FileNotFoundError(f"No extraction report ({_report_file(paths).name}). "
                                "Run the feature-extraction section first.")
    report.setdefault("cache_type", "dynamic")
    report.setdefault("spectral_features_per_set", {fs: SPECTRAL_FEATURE_COUNTS[fs] for fs in FEATURE_SETS})
    # Reports written by the previous project version use the feature-set names MFCC-DYN, PLP-DYN and
    # MFCC+PLP-DYN for the same files; they are translated to the current names.
    renamed = {"MFCC-DYN": "MFCC", "PLP-DYN": "PLP", "MFCC+PLP-DYN": "MFCC+PLP"}
    for key in ["spectral_features_per_set", "total_features_per_set", "missing_values_per_set",
                "sequence_feature_dims"]:
        if isinstance(report.get(key), dict):
            report[key] = {renamed.get(fs, fs): value for fs, value in report[key].items()}
    return report


def print_extraction_report(report):
    print("\nFeature extraction summary")
    print(f"  Cache version        : {report.get('cache_version')} (delta window {report.get('delta_width')} frames)")
    print(f"  Recordings processed : {report['recordings_processed']}")
    print(f"  Failed extractions   : {report['failed_extractions']}")
    for group, n in report["feature_counts"].items():
        print(f"  {group:<14} features: {n}")
    spectral = report.get("spectral_features_per_set", {})
    for feature_set, n in report["total_features_per_set"].items():
        if feature_set not in MODEL_INPUT_COUNTS:
            continue
        detail = ""
        if feature_set in spectral:
            detail = f" = {spectral[feature_set]} MFCC/PLP + {n - spectral[feature_set]} prosodic/voice quality"
        print(f"  Feature set {feature_set:<9}: {n} cached features{detail} "
              f"(+2 demographic = {MODEL_INPUT_COUNTS[feature_set]} classical-model inputs)")
    print(f"  Missing values per set: {report['missing_values_per_set']}")
    print(f"  Sequence length (frames): {report['sequence_frames']}")
    print(f"  Sequence channels per set: {report.get('sequence_feature_dims')}")


# ---------------------------------------------------------------------------
# Loading cached features
# ---------------------------------------------------------------------------
def load_feature_set(paths, feature_set):
    """
    Fixed-length features (one row per UID) for one feature set. The report version and the
    columns are validated against the feature-set definition, so a stale or wrong cache (for
    example an old static-only file) raises an error instead of being used silently.
    """
    file = _feature_file(paths, feature_set)
    if not file.exists():
        raise FileNotFoundError(f"{file.name} not found. Run the feature-extraction section first.")
    problem = _report_problem(paths)
    if problem:
        raise ValueError(f"Feature cache is stale ({problem}). Re-run feature extraction with "
                         "FORCE_REEXTRACT = True.")
    table = pd.read_csv(file, dtype={"uid": str})
    problems = feature_set_column_problems(feature_set, table.columns)
    if problems:
        raise ValueError(f"{file.name} does not match feature set {feature_set}: {problems}. "
                         "Re-run feature extraction with FORCE_REEXTRACT = True.")
    if table["uid"].duplicated().any():
        raise ValueError(f"{file.name} contains duplicated UIDs.")
    return table


def load_sequences(paths, feature_set):
    """
    Frame-level sequences {uid: array (frames, channels)}. MFCC+PLP is concatenated here
    (MFCC channels first, then PLP). The channel count of every sequence is checked against
    utils.SEQUENCE_PART_DIMS (39 per stream).
    """
    problem = _report_problem(paths)
    if problem:
        raise ValueError(f"Sequence cache is stale ({problem}). Re-run feature extraction with "
                         "FORCE_REEXTRACT = True.")
    parts = []
    for part in SEQUENCE_PARTS[feature_set]:
        file = _sequence_file(paths, part)
        if not file.exists():
            raise FileNotFoundError(f"{file.name} not found. Run the feature-extraction section first.")
        with np.load(file) as data:
            sequences = {uid: data[uid] for uid in data.files}
        expected = SEQUENCE_PART_DIMS[part]
        wrong = [uid for uid, s in sequences.items() if s.ndim != 2 or s.shape[1] != expected]
        if wrong:
            raise ValueError(f"{file.name}: {len(wrong)} sequences do not have {expected} channels. "
                             "Re-run feature extraction with FORCE_REEXTRACT = True.")
        parts.append(sequences)
    if len(parts) == 1:
        return parts[0]

    common = set(parts[0]).intersection(*[set(p) for p in parts[1:]])
    if any(len(p) != len(common) for p in parts):
        print(f"  Warning: {max(len(p) for p in parts) - len(common)} UIDs are missing from one sequence part "
              "and are skipped.")
    combined = {}
    for uid in [u for u in parts[0] if u in common]:
        arrays = [p.pop(uid) for p in parts]      # pop() frees each part while the combined arrays are built
        n_frames = min(len(a) for a in arrays)
        combined[uid] = np.concatenate([a[:n_frames] for a in arrays], axis=1)
    return combined


def describe_sequence_cache(paths, feature_set):
    """Quick check of a sequence cache without loading it: recordings and channels per part."""
    channels, recordings = [], []
    for part in SEQUENCE_PARTS[feature_set]:
        with np.load(_sequence_file(paths, part)) as data:
            recordings.append(len(data.files))
            channels.append(int(data[data.files[0]].shape[1]) if data.files else 0)
    return {"feature_set": feature_set, "parts": SEQUENCE_PARTS[feature_set], "channels_per_part": channels,
            "channels": sum(channels), "expected_channels": SEQUENCE_DIMS[feature_set],
            "recordings": min(recordings)}


def build_model_sequence(sequences, parts, width=None):
    """
    Model input for ONE recording, built from {"mfcc": (T, 13), "plp": (T, 13)} (the static
    sequences returned by extract_features_from_audio). Dynamic parts ('mfcc_dynamic',
    'plp_dynamic') are derived here exactly as in the cache (derivatives over the whole
    sequence); the parts are then concatenated along the channel axis.
    """
    arrays = []
    for part in parts:
        base = part[:-len("_dynamic")] if part.endswith("_dynamic") else None
        if part in sequences:
            arrays.append(np.asarray(sequences[part], dtype=np.float32))
        elif base is not None and base in sequences:
            arrays.append(dynamic_sequence(sequences[base], width))
        else:
            raise KeyError(f"Sequence part '{part}' is not available (given: {list(sequences)}).")
    n_frames = min(len(a) for a in arrays)
    return np.concatenate([a[:n_frames] for a in arrays], axis=1)
