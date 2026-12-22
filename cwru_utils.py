"""
Helper functions shared by all CWRU scripts.

Simple idea of this project
---------------------------
A bearing is a small ring of steel balls inside a motor. When it gets damaged, the motor
shakes in a special pattern. A sensor (accelerometer) records this shaking as a long list
of numbers. We cut that list into small pieces ("windows") and teach a model to say:
    Normal / Inner Race fault / Ball fault / Outer Race fault

Words used here
---------------
window      = one short piece of the vibration signal (2048 numbers = about 0.17 seconds)
recording   = one whole .mat file (one motor test run). Each recording gives many windows.
fs          = sampling rate = how many numbers per second the sensor recorded (12000 here)
rpm         = how fast the motor shaft turns (rotations per minute)
FFT         = a tool that shows "which vibration frequencies are strong"
envelope    = a trick that makes the repeating "hits" of a damaged bearing easy to see
BPFO, BPFI, BSF = the hit rates of an outer-race / inner-race / ball defect.
              They equal (shaft speed in Hz) x a fixed number from the bearing's geometry.
"""

import os
import re

import numpy as np
from scipy import signal as sp_signal
from scipy import stats
from scipy.io import loadmat

# ----------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------
FS = 12000            # sampling rate after we make everything 12 kHz
WINDOW = 2048         # numbers per window
STEP = 1024           # move forward 1024 numbers for the next window (50% overlap)

# Defect hit rates as multiples of the shaft rotation frequency.
# Published for the drive-end bearing (SKF 6205-2RS) used in the CWRU tests.
# BSF (ball spin frequency) is 2.357 x shaft speed (Smith & Randall, 2015). In real ball faults the
# EVEN harmonics (2 x BSF = 4.714, 4 x BSF) are often the strongest, so we look at the 1st and 2nd
# harmonic of BSF (the CWRU website quotes 4.7135, which is 2 x BSF).
DEFECT_FACTORS = {"BPFO": 3.5848, "BPFI": 5.4152, "BSF": 2.357}

# Typical motor speed for load 0, 1, 2, 3 HP (used only if a file has no RPM value)
LOAD_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}

CLASSES = ["Normal", "Inner Race", "Ball", "Outer Race"]

# File-number table for the standard "12k drive end" CWRU files.
# (label, fault size in inches, load in HP) for each file number.
ID_TABLE = {}


def _add(label, size, ids):
    for load, file_id in enumerate(ids):
        ID_TABLE[file_id] = (label, size, load)


_add("Normal", 0.0, [97, 98, 99, 100])
_add("Inner Race", 0.007, [105, 106, 107, 108])
_add("Ball", 0.007, [118, 119, 120, 121])
_add("Outer Race", 0.007, [130, 131, 132, 133])
_add("Inner Race", 0.014, [169, 170, 171, 172])
_add("Ball", 0.014, [185, 186, 187, 188])
_add("Outer Race", 0.014, [197, 198, 199, 200])
_add("Inner Race", 0.021, [209, 210, 211, 212])
_add("Ball", 0.021, [222, 223, 224, 225])
_add("Outer Race", 0.021, [234, 235, 236, 237])

_LABEL_WORDS = {"normal": "Normal", "ir": "Inner Race", "b": "Ball", "or": "Outer Race"}


def guess_label_from_filename(stem):
    """
    Works out (label, size, load) from a file name.
    Handles two styles:
      1) the original numbers:       105.mat, 118.mat, 97.mat ...
      2) descriptive names:          IR007_0.mat, B014_2.mat, OR021@6_1.mat, Normal_0.mat
    Returns None if it cannot understand the name.
    """
    if stem.isdigit() and int(stem) in ID_TABLE:
        return ID_TABLE[int(stem)]

    match = re.match(r"^(normal|ir|b|or)[_-]?(\d{3})?(@\d+)?[_-](\d)$", stem, re.IGNORECASE)
    if match:
        word, size, _, load = match.groups()
        label = _LABEL_WORDS[word.lower()]
        size_value = int(size) / 1000 if size else 0.0
        return (label, size_value, int(load))
    return None


# ----------------------------------------------------------------------------
# READING A .mat FILE
# ----------------------------------------------------------------------------
def read_mat_signal(path_or_file):
    """
    Reads the drive-end vibration signal from a CWRU .mat file.
    Returns: signal (numpy array at 12 kHz), rpm (float or None), note (text)
    """
    mat = loadmat(path_or_file)
    de_keys = [k for k in mat.keys() if k.endswith("_DE_time")]
    if not de_keys:
        raise ValueError("No '..._DE_time' signal found in this .mat file.")
    x = np.asarray(mat[de_keys[0]]).ravel().astype(np.float64)

    rpm_keys = [k for k in mat.keys() if k.endswith("RPM")]
    rpm = float(np.asarray(mat[rpm_keys[0]]).ravel()[0]) if rpm_keys else None

    note = ""
    # The normal-baseline files are usually recorded at 48 kHz (about 240,000 numbers).
    # The fault files at 12 kHz have about 120,000 numbers. We bring everything to 12 kHz.
    if len(x) > 200_000:
        x = sp_signal.decimate(x, 4, ftype="fir", zero_phase=True)
        note = "long recording: assumed 48 kHz and reduced to 12 kHz"
    return x, rpm, note


def cut_into_windows(x, window=WINDOW, step=STEP):
    """Cut a long signal into overlapping pieces. Each piece has its mean removed."""
    n = (len(x) - window) // step + 1
    if n <= 0:
        return np.empty((0, window))
    out = np.stack([x[i * step : i * step + window] for i in range(n)])
    return out - out.mean(axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# FEATURES  (numbers that describe one window)
# ----------------------------------------------------------------------------
def time_features(w):
    """Simple shape-of-the-wave numbers."""
    rms = np.sqrt(np.mean(w ** 2))
    peak = np.max(np.abs(w))
    mean_abs = np.mean(np.abs(w))
    return {
        "t_rms": rms,
        "t_peak": peak,
        "t_peak_to_peak": np.ptp(w),
        "t_skew": stats.skew(w),
        "t_kurtosis": stats.kurtosis(w),   # high value = sharp spikes (typical for bearing hits)
        "t_crest": peak / (rms + 1e-12),
        "t_shape": rms / (mean_abs + 1e-12),
        "t_impulse": peak / (mean_abs + 1e-12),
    }


def spectrum(w, fs=FS):
    """FFT amplitude spectrum (which frequencies are strong)."""
    win = np.hanning(len(w))
    amp = np.abs(np.fft.rfft(w * win)) * 2 / np.sum(win)
    freqs = np.fft.rfftfreq(len(w), d=1 / fs)
    return freqs, amp


def band_features(freqs, amp, n_bands=8, fmax=6000):
    """Share of vibration energy in 8 equal frequency bands."""
    edges = np.linspace(0, fmax, n_bands + 1)
    energy = np.array([np.sum(amp[(freqs >= lo) & (freqs < hi)] ** 2) for lo, hi in zip(edges[:-1], edges[1:])])
    energy = energy / (energy.sum() + 1e-12)
    return {f"f_band{i + 1}": e for i, e in enumerate(energy)}


def envelope_spectrum(w, fs=FS, band=(2000, 5500)):
    """
    Envelope analysis (the classic bearing-fault trick):
      1) keep only the high-frequency range where the 'hits' ring the structure
      2) take the envelope (outline) of that signal
      3) look at the FFT of the envelope: repeating hits show up as clear peaks
    """
    sos = sp_signal.butter(4, band, btype="bandpass", fs=fs, output="sos")
    filtered = sp_signal.sosfiltfilt(sos, w)
    env = np.abs(sp_signal.hilbert(filtered))
    env = env - env.mean()
    return spectrum(env, fs)


def defect_features(env_freqs, env_amp, rpm):
    """
    How strong is the envelope peak at the BPFO / BPFI / BSF frequency (and its double)?
    We divide by the 'normal background level' so the number is easy to compare.
    A bigger number means a clearer peak at exactly that defect frequency.
    """
    shaft_hz = rpm / 60.0
    floor_mask = (env_freqs > 10) & (env_freqs < 1000)
    floor = np.median(env_amp[floor_mask]) + 1e-12
    feats = {}
    for name, factor in DEFECT_FACTORS.items():
        for harmonic in (1, 2):
            f0 = shaft_hz * factor * harmonic
            near = (env_freqs > f0 * 0.97) & (env_freqs < f0 * 1.03)
            peak = env_amp[near].max() if near.any() else 0.0
            feats[f"e_{name}_x{harmonic}"] = np.log1p(peak / floor)
    return feats


def extract_features(w, rpm, fs=FS):
    """All features for ONE window. Returns a dict: name -> value."""
    feats = {}
    feats.update(time_features(w))
    freqs, amp = spectrum(w, fs)
    feats.update(band_features(freqs, amp))
    env_freqs, env_amp = envelope_spectrum(w, fs)
    feats.update(defect_features(env_freqs, env_amp, rpm))
    return feats


def basic_feature_names(all_names):
    """'Basic' set = time + FFT band features (no physics knowledge)."""
    return [n for n in all_names if n.startswith("t_") or n.startswith("f_")]
