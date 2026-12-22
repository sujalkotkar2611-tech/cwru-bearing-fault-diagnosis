"""
STEP 1 - Read all CWRU .mat files and build the dataset.

Run:
    python step1_build_dataset.py --data_dir path/to/your/mat/files

What it does:
  - reads every .mat file in the folder (also in sub-folders)
  - finds the label (Normal / Inner Race / Ball / Outer Race), fault size and motor load
  - cuts each recording into windows
  - saves:  cwru_windows.npz   (the windows and labels)
            recordings_table.csv  (one row per recording, so you can CHECK it)

IMPORTANT: look at recordings_table.csv after running. The 'load_from_rpm' column is a
safety check: it must match the 'load_hp' column. If not, the file name was probably
mapped to the wrong label.

If some of your files are not understood, make a file called labels.csv in the data folder
with the columns:  file,label,size,load
(example row:  myfile.mat,Inner Race,0.007,2)
Labels must be one of: Normal, Inner Race, Ball, Outer Race
"""

import argparse
import os

import numpy as np
import pandas as pd

from cwru_utils import LOAD_RPM, cut_into_windows, guess_label_from_filename, read_mat_signal


SKIP_FOLDERS = {"venv", ".venv", "env", "mlenv", "site-packages", "__pycache__", ".git", "node_modules", "outputs"}


def load_label_overrides(data_dir):
    path = os.path.join(data_dir, "labels.csv")
    if not os.path.exists(path):
        return {}
    table = pd.read_csv(path)
    return {str(r.file): (r.label, float(r.size), int(r.load)) for r in table.itertuples()}


def nearest_load_from_rpm(rpm):
    return min(LOAD_RPM, key=lambda load: abs(LOAD_RPM[load] - rpm))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="folder with the .mat files")
    parser.add_argument("--out", default="cwru_windows.npz")
    args = parser.parse_args()

    overrides = load_label_overrides(args.data_dir)
    mat_files = []
    for root, dirs, files in os.walk(args.data_dir):
        # Do not look inside virtual-environment folders (like 'mlenv') or other junk folders.
        # Python packages ship their own test .mat files, which would confuse us.
        dirs[:] = [
            d for d in dirs
            if d not in SKIP_FOLDERS and not os.path.exists(os.path.join(root, d, "pyvenv.cfg"))
        ]
        for name in files:
            if name.lower().endswith(".mat"):
                mat_files.append(os.path.join(root, name))
    mat_files.sort()
    print(f"Found {len(mat_files)} .mat files.")

    all_windows, all_meta, table_rows, skipped = [], [], [], []
    for rec_id, path in enumerate(mat_files):
        file_name = os.path.basename(path)
        stem = os.path.splitext(file_name)[0]
        info = overrides.get(file_name) or overrides.get(stem) or guess_label_from_filename(stem)
        if info is None:
            skipped.append(file_name + "  (not in the 12 kHz table. If this is a 48 kHz file, skipping it is correct)")
            continue
        label, size, load = info

        try:
            x, rpm, note = read_mat_signal(path)
        except Exception as error:  # noqa: BLE001
            skipped.append(f"{file_name}  ({error})")
            continue

        rpm_used = rpm if rpm else LOAD_RPM[load]
        windows = cut_into_windows(x)
        if len(windows) == 0:
            skipped.append(file_name + "  (signal too short)")
            continue

        all_windows.append(windows.astype(np.float32))
        for _ in range(len(windows)):
            all_meta.append((rec_id, label, size, load, rpm_used))
        table_rows.append({
            "recording_id": rec_id, "file": file_name, "label": label, "fault_size_in": size,
            "load_hp": load, "rpm_in_file": rpm, "load_from_rpm": nearest_load_from_rpm(rpm) if rpm else None,
            "n_samples": len(x), "n_windows": len(windows), "note": note,
        })

    if not all_windows:
        raise SystemExit("No usable recordings. Check --data_dir and the file names.")

    X = np.concatenate(all_windows)
    meta = pd.DataFrame(all_meta, columns=["recording_id", "label", "size", "load", "rpm"])
    np.savez_compressed(
        args.out,
        X=X,
        recording_id=meta["recording_id"].to_numpy(),
        label=meta["label"].to_numpy().astype(str),
        size=meta["size"].to_numpy(),
        load=meta["load"].to_numpy(),
        rpm=meta["rpm"].to_numpy(),
    )

    table = pd.DataFrame(table_rows)
    table.to_csv("recordings_table.csv", index=False)

    print(f"\nSaved {len(X):,} windows from {len(table)} recordings to {args.out}")
    print("\nRecordings per class:")
    print(table.groupby("label").size().to_string())
    print("\nWindows per class:")
    print(meta.groupby("label").size().to_string())

    mismatch = table.dropna(subset=["load_from_rpm"])
    mismatch = mismatch[mismatch["load_hp"] != mismatch["load_from_rpm"]]
    if len(mismatch):
        print("\nWARNING: load from file name and load from RPM do not match for:")
        print(mismatch[["file", "label", "load_hp", "rpm_in_file", "load_from_rpm"]].to_string(index=False))
    else:
        print("\nSanity check passed: load from file name matches load from RPM.")

    if skipped:
        print("\nSkipped files:")
        for s in skipped:
            print("  -", s)


if __name__ == "__main__":
    main()
