"""
Small web app for the CWRU bearing project.

Run (after step 1 and step 2, so the model file exists):
    streamlit run app.py

Upload a CWRU .mat file, pick a piece (window) of the signal, and the app shows:
  - the vibration wave
  - the frequency view (FFT)
  - the envelope view with the theoretical defect frequencies marked
  - the model's guess: Normal / Inner Race / Ball / Outer Race
"""

import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from cwru_utils import (
    DEFECT_FACTORS, FS, LOAD_RPM, cut_into_windows, envelope_spectrum, extract_features,
    read_mat_signal, spectrum,
)

MODEL_PATH = os.path.join("outputs", "cwru_rf_model.joblib")

st.set_page_config(page_title="Bearing Fault Checker", page_icon="⚙️", layout="wide")
st.title("⚙️ Bearing fault checker (CWRU data)")
st.caption("Upload one .mat file from the CWRU bearing dataset (drive-end signal).")

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Run step1_build_dataset.py and step2_run_experiments.py first.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


bundle = load_model()
uploaded = st.file_uploader("Choose a .mat file", type=["mat"])

if uploaded is not None:
    try:
        signal, rpm, note = read_mat_signal(uploaded)
    except Exception as error:  # noqa: BLE001
        st.error(f"Could not read this file: {error}")
        st.stop()

    if rpm is None:
        rpm = st.number_input("RPM was not found in the file. Enter motor speed (RPM):", 500.0, 4000.0, float(LOAD_RPM[0]))
    st.write(f"Signal length: **{len(signal):,}** samples  |  Motor speed: **{rpm:.0f} RPM**  |  Sampling rate used: **{FS} Hz**")
    if note:
        st.caption(note)

    windows = cut_into_windows(signal)
    if len(windows) == 0:
        st.error("This recording is too short.")
        st.stop()

    index = st.slider("Which piece of the signal?", 0, len(windows) - 1, 0)
    window = windows[index]

    features = extract_features(window, rpm)
    row = pd.DataFrame([features])[bundle["columns"]]
    probabilities = bundle["model"].predict_proba(row)[0]
    classes = bundle["model"].classes_
    best = classes[probabilities.argmax()]

    left, right = st.columns([1, 2])
    with left:
        st.subheader("Model guess")
        st.metric("Predicted condition", best, f"{probabilities.max() * 100:.0f}% sure")
        st.bar_chart(pd.Series(probabilities, index=classes))
        st.caption(
            "This model was trained on the whole dataset, so files from the same dataset are 'known' to it. "
            "The honest accuracy numbers are in results_table.csv (cross-load and cross-severity tests)."
        )
    with right:
        fig, axes = plt.subplots(3, 1, figsize=(8, 8))
        axes[0].plot(window, lw=0.7)
        axes[0].set_title("Vibration wave (one piece)")
        freqs, amp = spectrum(window)
        axes[1].plot(freqs, amp, lw=0.7)
        axes[1].set_xlim(0, 6000)
        axes[1].set_title("Frequency view (FFT)")
        env_freqs, env_amp = envelope_spectrum(window)
        axes[2].plot(env_freqs, env_amp, color="#333", lw=0.8)
        axes[2].set_xlim(0, 400)
        axes[2].set_title("Envelope view with defect frequencies")
        for (name, factor), color in zip(DEFECT_FACTORS.items(), ["red", "green", "blue"]):
            f0 = rpm / 60 * factor
            axes[2].axvline(f0, color=color, ls="--", lw=1, label=f"{name} {f0:.0f} Hz")
        axes[2].legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
else:
    st.info("Upload a .mat file to begin.")
