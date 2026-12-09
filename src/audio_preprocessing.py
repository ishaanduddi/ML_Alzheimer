# audio_preprocessing.py
# Loads MP3 recordings and cleans them before feature extraction.
#
# Pipeline (every step can be switched on/off in PREPROCESSING_CONFIG):
#   1. Load audio, convert to mono, resample to 16 kHz (soundfile + resample_poly,
#      librosa as a fallback), float32
#   2. RMS loudness normalisation to -23 dBFS (clipping-safe)
#   3. 80 Hz 4th-order high-pass Butterworth filter (zero-phase, sosfiltfilt)
#   4. Spectral Wiener noise reduction, H(f) = Sxx(f) / (Sxx(f) + Snn(f))  (paper Eq. 1),
#      noise spectrum from the quietest 10 % of frames, temporally smoothed power
#   5. Frame-level multivariate Mahalanobis speech/silence detection (VAD) on three
#      features per 25 ms frame (log energy, zero-crossing rate, spectral flatness),
#      decided every 10 ms, with an adaptive noise model and mask smoothing
#
# Pauses are NOT cut out. The "cleaned" waveform keeps its original length and
# only mutes the regions detected as silence, so pause durations and positions
# stay available for prosodic features. The original MP3 files are never changed.

from math import gcd

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

EPSILON = 1e-10

PREPROCESSING_CONFIG = {
    "sample_rate": 16000,

    "apply_loudness_normalization": True,
    "target_rms_db": -23.0,              # target RMS level in dBFS

    "apply_highpass_filter": True,
    "highpass_cutoff_hz": 80.0,
    "highpass_order": 4,

    "apply_noise_reduction": True,
    "noise_fft_size": 512,
    "noise_hop_length": 160,             # 10 ms at 16 kHz
    "noise_estimation_percentile": 10,   # quietest 10% of frames are used to estimate noise
    "wiener_smoothing_frames": 3,        # temporal smoothing of the noisy power spectrum
    "wiener_gain_floor": 0.1,            # never attenuate more than 20 dB -> protects weak speech
    "skip_noise_reduction_above_snr_db": None,  # None = always apply the Wiener filter

    "apply_silence_detection": True,
    "vad_frame_ms": 25,                  # analysis frame for the VAD features
    "decision_window_ms": 10,            # speech/silence decision resolution (mask hop)
    "vad_noise_percentile": 15,          # quietest 15% of frames (log energy) -> initial noise model
    "mahalanobis_threshold": 3.0,        # multivariate Mahalanobis distance threshold
    "covariance_regularization": 1e-2,   # ridge added to the noise covariance (relative)
    "noise_window_ms": 200,              # adaptive noise-model update interval
    "noise_update_margin_db": 3.0,       # only frames below the initial noise ceiling + 3 dB update the model
    "noise_learning_rate": 0.1,
    "median_filter_size": 5,             # median filtering of the raw 10 ms decisions
    "min_pause_ms": 150,                 # internal silent gaps shorter than this are filled
    "min_speech_ms": 100,                # isolated speech regions shorter than this are removed
    "min_speech_fraction": 0.20,         # below this, the threshold is lowered (fallback)
    "fallback_max_attempts": 5,
    "fallback_threshold_factor": 0.75,   # threshold multiplier per fallback attempt
    "fallback_min_threshold": 1.0,
}


def get_config(overrides=None):
    config = dict(PREPROCESSING_CONFIG)
    if overrides:
        config.update(overrides)
    return config


# ---------------------------------------------------------------------------
# Individual preprocessing steps
# ---------------------------------------------------------------------------
def load_audio(audio_path, sample_rate=16000):
    """
    Load any MP3/WAV file as a mono float32 signal at the requested sample rate.
    soundfile + scipy resample_poly is used first (fast, exact rational resampling);
    librosa is the fallback when soundfile cannot decode the file.
    """
    signal, sr = None, None
    try:
        data, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        signal = data.mean(axis=1)                       # mono
        if file_sr != sample_rate:
            divisor = gcd(int(file_sr), int(sample_rate))
            signal = resample_poly(signal, sample_rate // divisor, int(file_sr) // divisor)
        sr = sample_rate
    except Exception:
        try:
            signal, sr = librosa.load(str(audio_path), sr=sample_rate, mono=True)
        except Exception as error:
            raise RuntimeError(f"Could not load audio file {audio_path}: {error}") from error
    if signal is None or signal.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")
    signal = np.nan_to_num(np.asarray(signal, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return signal, sr


def normalize_loudness(signal, target_rms_db=-23.0):
    """Scale the signal so its RMS level equals target_rms_db (dBFS), without clipping."""
    if signal.size == 0:
        return signal
    rms = np.sqrt(np.mean(signal.astype(np.float64) ** 2))
    if rms < 1e-8:
        return signal.astype(np.float32)               # silent recording: nothing to scale
    normalized = signal * (10 ** (target_rms_db / 20) / rms)
    return _prevent_clipping(normalized)


def _prevent_clipping(signal, peak_limit=0.99):
    """Scale the whole signal down if its peak exceeds peak_limit (keeps the waveform shape)."""
    peak = np.max(np.abs(signal)) if signal.size else 0.0
    if peak > peak_limit:
        signal = signal * (peak_limit / peak)
    return signal.astype(np.float32)


def highpass_filter(signal, sample_rate, cutoff_hz=80.0, order=4):
    """Butterworth high-pass filter applied forwards and backwards (no phase shift)."""
    sos = butter(order, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    try:
        return sosfiltfilt(sos, signal).astype(np.float32)
    except ValueError:
        # sosfiltfilt needs a minimum length (padding); very short signals are left unfiltered.
        return signal.astype(np.float32)


def wiener_noise_reduction(signal, config):
    """
    Spectral Wiener filter.
      1. STFT (512-point FFT, 160-sample hop).
      2. Noise power spectrum Snn = mean power of the quietest 10 % of frames.
      3. The noisy power |Y|^2 is smoothed over 3 frames in time (less "musical noise").
      4. Speech power Sxx = max(smoothed |Y|^2 - Snn, 0).
      5. Gain H = Sxx / (Sxx + Snn + eps), limited to [gain floor, 1].
      6. Inverse STFT to exactly the original length.
    Returns (filtered_signal, applied, estimated_snr_db).
    """
    n_fft, hop = config["noise_fft_size"], config["noise_hop_length"]
    if len(signal) < n_fft:
        return signal.astype(np.float32), False, None       # too short for a reliable noise estimate

    stft = librosa.stft(signal, n_fft=n_fft, hop_length=hop, win_length=n_fft, window="hann")
    power = np.abs(stft) ** 2
    frame_energy = power.sum(axis=0)
    noise_frames = frame_energy <= np.percentile(frame_energy, config["noise_estimation_percentile"])
    if not noise_frames.any():
        noise_frames = frame_energy <= frame_energy.min()
    noise_psd = power[:, noise_frames].mean(axis=1, keepdims=True) + EPSILON

    snr_db = float(10 * np.log10((power.mean() + EPSILON) / noise_psd.mean()))
    skip_above = config.get("skip_noise_reduction_above_snr_db")
    if skip_above is not None and snr_db > skip_above:
        return signal.astype(np.float32), False, snr_db

    smoothed_power = uniform_filter1d(power, size=config["wiener_smoothing_frames"], axis=1, mode="nearest")
    speech_psd = np.maximum(smoothed_power - noise_psd, 0.0)
    gain = speech_psd / (speech_psd + noise_psd + EPSILON)
    gain = np.clip(np.nan_to_num(gain, nan=1.0), config["wiener_gain_floor"], 1.0)

    filtered = librosa.istft(stft * gain, hop_length=hop, win_length=n_fft, window="hann", length=len(signal))
    filtered = np.nan_to_num(filtered, nan=0.0, posinf=0.0, neginf=0.0)
    return filtered.astype(np.float32), True, snr_db


# ---------------------------------------------------------------------------
# Speech / silence detection (VAD)
# ---------------------------------------------------------------------------
def _find_runs(mask):
    """Return a list of (start, end, value) runs of identical values in a boolean array."""
    runs = []
    start = 0
    for i in range(1, len(mask) + 1):
        if i == len(mask) or mask[i] != mask[start]:
            runs.append((start, i, bool(mask[start])))
            start = i
    return runs


def _smooth_speech_mask(mask, min_pause_windows, min_speech_windows):
    """Fill very short internal gaps, then remove very short isolated speech bursts."""
    mask = mask.copy()
    runs = _find_runs(mask)
    for index, (start, end, is_speech) in enumerate(runs):
        is_internal = 0 < index < len(runs) - 1
        if not is_speech and is_internal and (end - start) < min_pause_windows:
            mask[start:end] = True
    for start, end, is_speech in _find_runs(mask):
        if is_speech and (end - start) < min_speech_windows:
            mask[start:end] = False
    return mask


def compute_vad_features(signal, sample_rate, config):
    """
    Three features for every 10 ms decision step, each computed on a 25 ms frame centred
    on that step (so mask[i] describes the time i*10 ms ... (i+1)*10 ms):
      0. log energy (dB)
      1. zero-crossing rate (fraction of sign changes)
      2. spectral flatness (geometric / arithmetic mean of the power spectrum, 0..1)
    Returns an array of shape (n_windows, 3).
    """
    hop = int(sample_rate * config["decision_window_ms"] / 1000)
    frame_length = max(hop, int(sample_rate * config["vad_frame_ms"] / 1000))
    n_windows = int(np.ceil(len(signal) / hop))

    # Pad so that every decision window has a full, centred analysis frame.
    pad_left = (frame_length - hop) // 2
    pad_right = max(0, (n_windows - 1) * hop + frame_length - pad_left - len(signal))
    mode = "reflect" if len(signal) > max(pad_left, pad_right) else "constant"
    padded = np.pad(signal.astype(np.float64), (pad_left, pad_right), mode=mode)
    frames = sliding_window_view(padded, frame_length)[::hop][:n_windows]

    log_energy = 10 * np.log10(np.mean(frames ** 2, axis=1) + EPSILON)
    signs = np.signbit(frames)
    zero_crossing_rate = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    window = np.hanning(frame_length)
    n_fft = int(2 ** np.ceil(np.log2(frame_length)))
    spectrum = np.abs(np.fft.rfft(frames * window, n=n_fft, axis=1)) ** 2 + EPSILON
    spectral_flatness = np.exp(np.mean(np.log(spectrum), axis=1)) / np.mean(spectrum, axis=1)

    return np.column_stack([log_energy, zero_crossing_rate, spectral_flatness])


def _regularized_covariance(covariance, feature_variance, strength):
    """Ridge regularisation so the covariance is always invertible (no singular matrix)."""
    ridge = strength * np.diag(covariance) + 1e-3 * strength * feature_variance + 1e-8
    return covariance + np.diag(ridge)


def _mahalanobis_distance(features, mean, covariance):
    """Multivariate Mahalanobis distance sqrt((x - mu)^T C^-1 (x - mu)) for every row."""
    difference = features - mean
    inverse = np.linalg.pinv(covariance)
    squared = np.einsum("ij,jk,ik->i", difference, inverse, difference)
    return np.sqrt(np.maximum(squared, 0.0))


def _mahalanobis_vad_pass(features, threshold, config):
    """
    One VAD pass with an adaptive noise model.
      - Initial noise model: mean vector and covariance of the quietest 15 % of frames
        (by log energy).
      - Every 200 ms block is classified with the current model: speech if the Mahalanobis
        distance > threshold AND the frame energy exceeds the noise mean energy.
      - After each block the model is updated (learning rate 0.1) with the block's frames
        that were classified as noise AND whose energy is below the initial noise energy
        ceiling + 3 dB, so speech frames never enter the noise model.
    Returns the raw (unsmoothed) boolean decision per 10 ms window.
    """
    n_windows, n_features = features.shape
    log_energy = features[:, 0]
    feature_variance = features.var(axis=0) + 1e-12

    n_noise = max(n_features + 1, int(np.ceil(n_windows * config["vad_noise_percentile"] / 100)))
    n_noise = min(n_noise, n_windows)
    noise_index = np.argsort(log_energy)[:n_noise]
    noise_features = features[noise_index]
    mean = noise_features.mean(axis=0)
    covariance = np.cov(noise_features, rowvar=False) if n_noise > 1 else np.diag(feature_variance)
    energy_ceiling = noise_features[:, 0].max() + config["noise_update_margin_db"]

    learning_rate = config["noise_learning_rate"]
    strength = config["covariance_regularization"]
    block = max(1, int(config["noise_window_ms"] / config["decision_window_ms"]))
    decisions = np.zeros(n_windows, dtype=bool)

    for start in range(0, n_windows, block):
        part = features[start:start + block]
        distance = _mahalanobis_distance(part, mean, _regularized_covariance(covariance, feature_variance, strength))
        is_speech = (distance > threshold) & (part[:, 0] > mean[0])
        decisions[start:start + block] = is_speech

        update = part[(~is_speech) & (part[:, 0] < energy_ceiling)]
        if len(update) > 0:
            new_mean = (1 - learning_rate) * mean + learning_rate * update.mean(axis=0)
            deviation = update - new_mean
            block_covariance = deviation.T @ deviation / len(update)
            covariance = (1 - learning_rate) * covariance + learning_rate * block_covariance
            mean = new_mean
    return decisions


def _clean_speech_mask(raw_mask, config):
    """Median filter (size 5), fill gaps < 150 ms, remove speech bursts < 100 ms."""
    size = max(1, int(config["median_filter_size"]))
    mask = median_filter(raw_mask.astype(np.uint8), size=size, mode="nearest").astype(bool)
    min_pause_windows = max(1, int(round(config["min_pause_ms"] / config["decision_window_ms"])))
    min_speech_windows = max(1, int(round(config["min_speech_ms"] / config["decision_window_ms"])))
    return _smooth_speech_mask(mask, min_pause_windows, min_speech_windows)


def detect_speech_mahalanobis_with_info(signal, sample_rate, config):
    """
    Frame-level multivariate Mahalanobis VAD (idea of Saha, Chakroborty & Senapati, 2005,
    extended to three features and an adaptive noise model).

    If less than 20 % of the recording is detected as speech, the threshold is lowered step
    by step (x 0.75, at most 5 attempts, never below 1.0). If detection still finds little
    speech, the last result is kept - the recording is NOT simply marked as all speech.
    Returns (speech_mask, info) with one boolean per 10 ms window.
    """
    features = compute_vad_features(signal, sample_rate, config)
    threshold = float(config["mahalanobis_threshold"])
    mask = _clean_speech_mask(_mahalanobis_vad_pass(features, threshold, config), config)
    attempts = 0
    while (mask.mean() < config["min_speech_fraction"] and attempts < config["fallback_max_attempts"]
           and threshold > config["fallback_min_threshold"]):
        attempts += 1
        threshold = max(config["fallback_min_threshold"], threshold * config["fallback_threshold_factor"])
        mask = _clean_speech_mask(_mahalanobis_vad_pass(features, threshold, config), config)

    info = {
        "vad_fallback_used": attempts > 0,
        "vad_fallback_attempts": attempts,
        "vad_threshold_used": threshold,
        "speech_fraction": float(mask.mean()) if mask.size else 0.0,
    }
    return mask, info


def detect_speech_mahalanobis(signal, sample_rate, config):
    """Boolean speech mask with one value per 10 ms window (True = speech). See *_with_info."""
    return detect_speech_mahalanobis_with_info(signal, sample_rate, config)[0]


def mask_to_segments(mask, hop_seconds, total_duration=None):
    """Convert a speech mask into a list of (start_s, end_s) speech segments."""
    segments = [(start * hop_seconds, end * hop_seconds) for start, end, is_speech in _find_runs(mask) if is_speech]
    if total_duration is not None:
        segments = [(start, min(end, total_duration)) for start, end in segments]
    return segments


def mask_to_samples(mask, window_length, n_samples):
    return np.repeat(mask, window_length)[:n_samples]


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def preprocess_audio(audio_path, config=None):
    """
    Run the full preprocessing pipeline on one file.
    Returns a dictionary with:
      original  - mono 16 kHz waveform before any cleaning
      filtered  - after loudness normalisation and high-pass filter (before noise reduction)
      enhanced  - after loudness normalisation, high-pass filter and noise reduction
      cleaned   - enhanced waveform with silence regions muted (same length; timing kept)
      speech_mask (one bool per 10 ms), mask_hop_seconds (0.01), speech_segments,
      sample_rate, noise_reduction_applied, estimated_snr_db
      + VAD diagnostics: vad_fallback_used, vad_fallback_attempts, vad_threshold_used,
        speech_fraction
    """
    config = get_config(config)
    original, sr = load_audio(audio_path, config["sample_rate"])
    if len(original) < int(0.1 * sr):
        raise ValueError(f"Recording is too short (< 0.1 s): {audio_path}")

    enhanced = original.copy()
    if config["apply_loudness_normalization"]:
        enhanced = normalize_loudness(enhanced, config["target_rms_db"])
    if config["apply_highpass_filter"]:
        enhanced = highpass_filter(enhanced, sr, config["highpass_cutoff_hz"], config["highpass_order"])
    filtered = enhanced.copy()     # after loudness normalisation + high-pass, before noise reduction
    noise_reduction_applied, snr_db = False, None
    if config["apply_noise_reduction"]:
        enhanced, noise_reduction_applied, snr_db = wiener_noise_reduction(enhanced, config)
    enhanced = _prevent_clipping(enhanced)

    window_length = int(sr * config["decision_window_ms"] / 1000)
    hop_seconds = config["decision_window_ms"] / 1000
    if config["apply_silence_detection"]:
        speech_mask, vad_info = detect_speech_mahalanobis_with_info(enhanced, sr, config)
    else:
        speech_mask = np.ones(int(np.ceil(len(enhanced) / window_length)), dtype=bool)
        vad_info = {"vad_fallback_used": False, "vad_fallback_attempts": 0,
                    "vad_threshold_used": None, "speech_fraction": 1.0}

    # Silence is muted, never removed: the cleaned waveform keeps the original timeline.
    cleaned = enhanced * mask_to_samples(speech_mask, window_length, len(enhanced))

    return {
        "sample_rate": sr,
        "original": original,
        "filtered": filtered.astype(np.float32),
        "enhanced": enhanced,
        "cleaned": cleaned.astype(np.float32),
        "speech_mask": speech_mask.astype(bool),
        "mask_hop_seconds": hop_seconds,
        "speech_segments": mask_to_segments(speech_mask, hop_seconds, len(enhanced) / sr),
        "noise_reduction_applied": noise_reduction_applied,
        "estimated_snr_db": snr_db,
        **vad_info,
    }


def save_cleaned_audio(result, output_path):
    sf.write(str(output_path), result["cleaned"], result["sample_rate"])


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def _spectrogram_db(signal, n_fft=512, hop_length=160):
    magnitude = np.abs(librosa.stft(signal, n_fft=n_fft, hop_length=hop_length))
    return librosa.amplitude_to_db(magnitude, ref=np.max(magnitude) + 1e-12, top_db=80)


def plot_preprocessing_stages(audio_path, uid, output_path=None, config=None, result=None, subtitle=None):
    """
    One figure per recording, showing only the stages that the pipeline really computed:
      (a) original waveform
      (b) after loudness normalisation + 80 Hz high-pass filter (if the result has this stage)
      (c) after Wiener noise reduction, detected speech regions shaded (if noise reduction was applied;
          otherwise the panel states that the signal was left unchanged by this step)
      (d) final cleaned speech (silence muted, pause timing preserved)
      (e) original spectrogram, (f) cleaned spectrogram
    All panels use the same 16 kHz sample rate and time axis. subtitle (optional) is added below the
    main title, e.g. the sample category and true / predicted labels.
    """
    if result is None:
        result = preprocess_audio(audio_path, config)
    sr = result["sample_rate"]
    duration = len(result["original"]) / sr
    time = np.arange(len(result["original"])) / sr

    nr_applied = bool(result.get("noise_reduction_applied"))
    waveforms = [(result["original"], "Original waveform (mono, 16 kHz)", False)]
    if result.get("filtered") is not None:
        waveforms.append((result["filtered"], "After loudness normalisation and 80 Hz high-pass filter", False))
    if result.get("enhanced") is not None:
        title = ("After Wiener noise reduction (shaded = detected speech)" if nr_applied else
                 "Noise reduction not applied (estimated SNR high enough); shaded = detected speech")
        waveforms.append((result["enhanced"], title, True))
    waveforms.append((result["cleaned"], "Final cleaned speech (silence muted, pause timing preserved)", False))
    spectrograms = [(result["original"], "Original spectrogram"), (result["cleaned"], "Cleaned spectrogram")]

    n_panels = len(waveforms) + len(spectrograms)
    fig, axes = plt.subplots(n_panels, 1, figsize=(13, 2.8 * n_panels), layout="constrained")
    letters = "abcdefgh"
    for i, (ax, (signal, title, shade)) in enumerate(zip(axes, waveforms)):
        ax.plot(time, signal, linewidth=0.4, color="#4C72B0")
        ax.set_title(f"({letters[i]}) {title}", fontsize=10, loc="left")
        ax.set_ylabel("Amplitude")
        ax.set_xlim(0, duration)
        if shade:
            for start, end in result["speech_segments"]:
                ax.axvspan(start, end, color="#55A868", alpha=0.15)

    hop = 160
    image = None
    for j, (signal, title) in enumerate(spectrograms):
        ax = axes[len(waveforms) + j]
        image = librosa.display.specshow(_spectrogram_db(signal, hop_length=hop), sr=sr, hop_length=hop,
                                         x_axis="time", y_axis="hz", ax=ax, cmap="magma",
                                         vmin=-80, vmax=0)
        ax.set_title(f"({letters[len(waveforms) + j]}) {title}", fontsize=10, loc="left")
        ax.set_xlim(0, duration)
    # One colour bar attached to all panels keeps every panel the same width (aligned time axes).
    fig.colorbar(image, ax=list(axes), format="%+2.0f dB", shrink=0.3, label="Spectrogram level")
    axes[-1].set_xlabel("Time (s)")

    nr_text = "applied" if nr_applied else "not applied"
    speech_text = ""
    if result.get("speech_fraction") is not None:
        speech_text = f"  |  speech {100 * result['speech_fraction']:.0f}% of recording"
        if result.get("vad_fallback_used"):
            speech_text += " (VAD fallback used)"
    title = f"Audio preprocessing - UID {uid}  |  noise reduction {nr_text}{speech_text}"
    if subtitle:
        title += "\n" + str(subtitle)
    fig.suptitle(title, fontsize=12)
    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")   # 300 DPI for publication
    return fig
