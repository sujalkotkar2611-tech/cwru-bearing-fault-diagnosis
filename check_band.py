"""
BAND CHECK - look closer at recordings that failed the label check.

The label check used ONE envelope frequency band (2000-5500 Hz). Different faults can ring the
machine at different frequencies, so a fault can look invisible in one band and obvious in another.
This script tries several bands for the files you choose and compares them with healthy and
clearly-faulty reference files.

Run (default compares the suspicious Outer Race 0.014" files with references):
    python check_band.py
or choose your own files:
    python check_band.py --files 197.mat 130.mat 234.mat 97.mat

How to read the output:
  - 'size of peak at BPFO / BPFI / BSF': higher = clearer peak at that defect frequency.
    Around 1.0 means "nothing special" (healthy files sit around 0.9 to 1.2).
  - 'kurtosis' high = sharp spikes. 'rms' = how strongly it shakes overall.
"""

import argparse

import numpy as np
import pandas as pd

from cwru_utils import DEFECT_FACTORS, defect_features, envelope_spectrum, time_features

BANDS = [(500, 2000), (1000, 3000), (2000, 5500), (3000, 5500), (4000, 5800)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="cwru_windows.npz")
    parser.add_argument("--table", default="recordings_table.csv")
    parser.add_argument("--files", nargs="+", default=["197.mat", "198.mat", "130.mat", "234.mat", "97.mat"])
    parser.add_argument("--windows_per_recording", type=int, default=30)
    args = parser.parse_args()

    data = np.load(args.data, allow_pickle=False)
    X, rec_ids, rpm = data["X"], data["recording_id"], data["rpm"]
    table = pd.read_csv(args.table)

    rows = []
    for file_name in args.files:
        match = table[table["file"] == file_name]
        if match.empty:
            print(f"(skipping {file_name}: not in recordings_table.csv)")
            continue
        info = match.iloc[0]
        idx = np.where(rec_ids == info["recording_id"])[0]
        idx = idx[np.linspace(0, len(idx) - 1, min(args.windows_per_recording, len(idx))).astype(int)]
        base = pd.DataFrame([time_features(X[i].astype(np.float64)) for i in idx]).mean()
        for band in BANDS:
            feats = []
            for i in idx:
                freqs, amp = envelope_spectrum(X[i].astype(np.float64), band=band)
                feats.append(defect_features(freqs, amp, rpm[i]))
            mean = pd.DataFrame(feats).mean()
            rows.append({
                "file": file_name, "label": info["label"], "size": info["fault_size_in"],
                "band_Hz": f"{band[0]}-{band[1]}",
                "BPFO": round(max(mean["e_BPFO_x1"], mean["e_BPFO_x2"]), 2),
                "BPFI": round(max(mean["e_BPFI_x1"], mean["e_BPFI_x2"]), 2),
                "BSF": round(max(mean["e_BSF_x1"], mean["e_BSF_x2"]), 2),
                "rms": round(base["t_rms"], 4), "kurtosis": round(base["t_kurtosis"], 2),
            })

    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nSend me this full output.")


if __name__ == "__main__":
    main()
