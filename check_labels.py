"""
LABEL CHECK - are the file labels believable?

Why this exists: step 1 only checks that the MOTOR LOAD in the file name matches the RPM inside the
file. It does NOT check the fault type or the fault size. Those come from a table of file numbers,
and a mistake there would go unnoticed.

This script uses physics to double-check. For every recording it measures how strong the
envelope peak is at each defect frequency:
    Outer Race fault -> strongest peak should be at BPFO
    Inner Race fault -> strongest peak should be at BPFI
    Ball fault       -> should be BSF, but this one is often weak in real data (so "?" is OK)
    Normal           -> all peaks should be small

Run (after step 1):
    python check_labels.py
"""

import argparse

import numpy as np
import pandas as pd

from cwru_utils import DEFECT_FACTORS, defect_features, envelope_spectrum

EXPECTED = {"Outer Race": "BPFO", "Inner Race": "BPFI", "Ball": "BSF"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="cwru_windows.npz")
    parser.add_argument("--table", default="recordings_table.csv")
    parser.add_argument("--windows_per_recording", type=int, default=30)
    args = parser.parse_args()

    data = np.load(args.data, allow_pickle=False)
    X, rec_ids, rpm = data["X"], data["recording_id"], data["rpm"]
    table = pd.read_csv(args.table).set_index("recording_id")

    rows = []
    for rec in np.unique(rec_ids):
        idx = np.where(rec_ids == rec)[0]
        idx = idx[np.linspace(0, len(idx) - 1, min(args.windows_per_recording, len(idx))).astype(int)]
        feats = []
        for i in idx:
            freqs, amp = envelope_spectrum(X[i].astype(np.float64))
            feats.append(defect_features(freqs, amp, rpm[i]))
        mean = pd.DataFrame(feats).mean()
        strength = {n: max(mean[f"e_{n}_x1"], mean[f"e_{n}_x2"]) for n in DEFECT_FACTORS}
        strongest = max(strength, key=strength.get)

        info = table.loc[rec]
        label = info["label"]
        if label in ("Outer Race", "Inner Race"):
            verdict = "ok" if strongest == EXPECTED[label] else "NO  <-- suspicious"
        elif label == "Ball":
            verdict = "ok" if strongest == "BSF" else "? (ball faults are often unclear)"
        else:
            verdict = "-"
        rows.append({
            "file": info["file"], "label": label, "size": info["fault_size_in"], "load": info["load_hp"],
            "BPFO": round(strength["BPFO"], 2), "BPFI": round(strength["BPFI"], 2),
            "BSF": round(strength["BSF"], 2), "strongest": strongest, "check": verdict,
        })

    result = pd.DataFrame(rows).sort_values(["label", "size", "load"])
    pd.set_option("display.width", 200)
    print(result.to_string(index=False))

    print("\nSUMMARY per group (label, size): how many recordings agree with the physics")
    for (label, size), group in result.groupby(["label", "size"]):
        if label in ("Outer Race", "Inner Race"):
            agree = (group["check"] == "ok").sum()
            print(f"  {label:11s} {size:5.3f}\"  {agree}/{len(group)} agree")
    print("\nIf a whole group says 0/4 or 1/4, the file-number table may be wrong for that group.")
    print("Send me this full output.")


if __name__ == "__main__":
    main()
