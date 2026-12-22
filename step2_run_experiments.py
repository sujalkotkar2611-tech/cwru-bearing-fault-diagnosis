"""
STEP 2 - Honest experiments on the CWRU windows.

Run (after step 1):
    python step2_run_experiments.py                # fast, uses Random Forest only
    python step2_run_experiments.py --cnn          # also trains a small 1D-CNN (needs PyTorch)
    python step2_run_experiments.py --cnn --epochs 20

THE BIG IDEA
------------
Most CWRU projects cut recordings into windows and then split windows RANDOMLY into
train and test. Windows from the same recording are nearly the same, so the model just
memorizes the recording and gets ~99%. That does not prove it can find faults.

Here we test the model in 3 different ways:
  1) RANDOM WINDOWS  : the "easy and misleading" way
  2) CROSS-LOAD      : train on 3 motor loads, test on the 4th load it has never seen
                       (repeated 4 times, we show the average)
  3) CROSS-SEVERITY  : leave one fault size out: train on two sizes, test on the third
                       (3 folds, each fold prints its own accuracy)
and we compare two feature sets (and optionally a CNN):
  - BASIC   : simple wave-shape numbers + energy in frequency bands
  - PHYSICS : BASIC + envelope peaks at the bearing defect frequencies (BPFO, BPFI, BSF)

The important result is the GAP between protocol 1 and protocols 2 and 3.
"""

import argparse
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from cwru_utils import (
    CLASSES, DEFECT_FACTORS, FS, basic_feature_names, envelope_spectrum, extract_features,
)

SEED = 42


# ----------------------------------------------------------------------------
# LOAD DATA AND BUILD FEATURES
# ----------------------------------------------------------------------------
def load_windows(path):
    data = np.load(path, allow_pickle=False)
    meta = pd.DataFrame({
        "recording_id": data["recording_id"], "label": data["label"],
        "size": data["size"], "load": data["load"], "rpm": data["rpm"],
    })
    return data["X"], meta


def build_feature_table(X, meta):
    print(f"[features] computing features for {len(X):,} windows (takes a short while) ...")
    rows = [extract_features(X[i].astype(np.float64), meta["rpm"].iloc[i]) for i in range(len(X))]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# THE THREE WAYS OF SPLITTING
# ----------------------------------------------------------------------------
def make_protocols(meta):
    """Returns (protocols, fold_names). Each protocol is a list of (train_index, test_index)."""
    labels = meta["label"].to_numpy()
    loads = meta["load"].to_numpy()
    sizes = meta["size"].to_numpy()
    index = np.arange(len(meta))
    normal = labels == "Normal"
    protocols, fold_names = {}, {}

    # 1) random windows (misleading)
    name = "1. Random windows (misleading)"
    train_i, test_i = train_test_split(index, test_size=0.25, stratify=labels, random_state=SEED)
    protocols[name] = [(train_i, test_i)]
    fold_names[name] = ["random 25%"]

    # 2) cross-load: leave one load out
    name = "2. Cross-load (unseen load)"
    folds, names = [], []
    for held_out in sorted(set(loads)):
        folds.append((index[loads != held_out], index[loads == held_out]))
        names.append(f"load {held_out} HP")
    if len(folds) >= 2:
        protocols[name], fold_names[name] = folds, names

    # 3) leave-one-severity-out: train on two fault sizes, test on the third.
    #    Normal has no size, so each fold holds out ONE load of Normal for testing.
    #    NOTE: in CWRU every fault size was a separately re-installed bearing, so this test
    #    also changes the "assembly", not only the size (see PROBLEM_STATEMENT.md).
    name = "3. Leave-one-severity-out (unseen fault size)"
    folds, names = [], []
    normal_load_for = {0.007: 0, 0.014: 1, 0.021: 2}
    for size in (0.007, 0.014, 0.021):
        is_size = np.isclose(sizes, size)
        if not is_size.any():
            continue
        test_mask = is_size | (normal & (loads == normal_load_for[size]))
        train_mask = ~test_mask
        if len(set(labels[train_mask])) < 2:
            continue
        folds.append((index[train_mask], index[test_mask]))
        names.append(f'fault size {size}"')
    if len(folds) >= 2:
        protocols[name], fold_names[name] = folds, names
    return protocols, fold_names


# ----------------------------------------------------------------------------
# RANDOM FOREST EVALUATION
# ----------------------------------------------------------------------------
def evaluate_forest(F, y, folds, columns, n_trees, names=None):
    accs, f1s, all_true, all_pred = [], [], [], []
    for k, (train_i, test_i) in enumerate(folds):
        if len(set(y[train_i])) < 2:
            continue
        model = RandomForestClassifier(
            n_estimators=n_trees, class_weight="balanced", n_jobs=-1, random_state=SEED
        )
        model.fit(F.iloc[train_i][columns], y[train_i])
        pred = model.predict(F.iloc[test_i][columns])
        accs.append(accuracy_score(y[test_i], pred))
        f1s.append(f1_score(y[test_i], pred, average="macro", zero_division=0))
        all_true.extend(y[test_i])
        all_pred.extend(pred)
        if names and len(folds) > 1:
            cm = confusion_matrix(y[test_i], pred, labels=CLASSES)
            parts = [
                f"{c.split()[0]} {cm[i, i] / cm[i].sum() * 100:.0f}%" if cm[i].sum() > 0 else f"{c.split()[0]} n/a"
                for i, c in enumerate(CLASSES)
            ]
            print(f"      held out {names[k]}: accuracy {accs[-1] * 100:.1f}%   recall -> " + " | ".join(parts))
    return accs, f1s, all_true, all_pred


def print_confusion(true, pred):
    """Prints which classes get mixed up, and the recall (share found) of each class."""
    cm = confusion_matrix(true, pred, labels=CLASSES)
    table = pd.DataFrame(cm, index=[f"real {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
    print(table.to_string())
    recalls = [f"{c}: {cm[i, i] / max(cm[i].sum(), 1) * 100:.0f}%" for i, c in enumerate(CLASSES)]
    print("      recall per class ->", "  |  ".join(recalls))


def pretty(values):
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0] * 100:.1f}%"
    return f"{np.mean(values) * 100:.1f}% +/- {np.std(values) * 100:.1f}"


# ----------------------------------------------------------------------------
# OPTIONAL: SMALL 1D-CNN (PyTorch)
# ----------------------------------------------------------------------------
def evaluate_cnn(X, y, folds, epochs):
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("[cnn] PyTorch is not installed. Install it from https://pytorch.org and run again with --cnn.")
        return None

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    class_to_int = {c: i for i, c in enumerate(CLASSES)}
    y_int = np.array([class_to_int[v] for v in y])
    # Each window is scaled to mean 0 / std 1 (the CNN looks at the SHAPE of the wave)
    Xz = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)
    Xz = Xz.astype(np.float32)

    def make_model():
        return nn.Sequential(
            nn.Conv1d(1, 16, 15, stride=2, padding=7), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 9, padding=4), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, len(CLASSES)),
        )

    accs, f1s = [], []
    for fold_no, (train_i, test_i) in enumerate(folds, start=1):
        if len(set(y_int[train_i])) < 2:
            continue
        model = make_model()
        counts = np.bincount(y_int[train_i], minlength=len(CLASSES)).astype(np.float32)
        weights = np.where(counts > 0, counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), 0.0)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        xt = torch.tensor(Xz[train_i]).unsqueeze(1)
        yt = torch.tensor(y_int[train_i])
        for _ in range(epochs):
            model.train()
            order = torch.randperm(len(xt))
            for start in range(0, len(xt), 64):
                batch = order[start:start + 64]
                if len(batch) < 2:
                    continue
                optimizer.zero_grad()
                loss = loss_fn(model(xt[batch]), yt[batch])
                loss.backward()
                optimizer.step()

        model.eval()
        preds = []
        with torch.no_grad():
            xe = torch.tensor(Xz[test_i]).unsqueeze(1)
            for start in range(0, len(xe), 512):
                preds.append(model(xe[start:start + 512]).argmax(dim=1).numpy())
        pred = np.concatenate(preds)
        accs.append(accuracy_score(y_int[test_i], pred))
        f1s.append(f1_score(y_int[test_i], pred, average="macro", zero_division=0))
        print(f"[cnn] fold {fold_no}/{len(folds)}: accuracy {accs[-1] * 100:.1f}%")
    return accs, f1s


# ----------------------------------------------------------------------------
# PLOTS
# ----------------------------------------------------------------------------
def plot_envelope_examples(X, meta, out_dir):
    """Shows that the envelope peak lines up with the theoretical defect frequency."""
    fig, axes = plt.subplots(len(CLASSES), 1, figsize=(8, 9), sharex=True)
    for ax, label in zip(axes, CLASSES):
        subset = meta[(meta["label"] == label)]
        if label != "Normal":
            preferred = subset[np.isclose(subset["size"], 0.014)]
            subset = preferred if len(preferred) else subset
        if len(subset) == 0:
            ax.set_title(f"{label}: no data")
            continue
        first_rec = subset["recording_id"].iloc[0]
        idx = subset.index[subset["recording_id"] == first_rec][:20]
        rpm = meta.loc[idx[0], "rpm"]
        amps = []
        for i in idx:
            freqs, amp = envelope_spectrum(X[i].astype(np.float64))
            amps.append(amp)
        mean_amp = np.mean(amps, axis=0)
        ax.plot(freqs, mean_amp, color="#333")
        ax.set_xlim(0, 400)
        ax.set_title(f"{label}  (size {meta.loc[idx[0], 'size']}\", load {meta.loc[idx[0], 'load']} HP)", fontsize=10)
        for (name, factor), color in zip(DEFECT_FACTORS.items(), ["red", "green", "blue"]):
            ax.axvline(rpm / 60 * factor, color=color, ls="--", lw=1, label=f"{name} = {rpm / 60 * factor:.0f} Hz")
        ax.legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("Frequency (Hz)  -  envelope spectrum, average of 20 windows")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "envelope_examples.png"), dpi=130)
    plt.close(fig)


def plot_confusion(true, pred, title, path):
    cm = confusion_matrix(true, pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels(CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Real")
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_results(results, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    models = [c for c in results.columns if c.endswith("_acc_value")]
    width = 0.8 / len(models)
    for k, col in enumerate(models):
        ax.bar(np.arange(len(results)) + k * width, results[col] * 100, width, label=col.replace("_acc_value", ""))
    ax.set_xticks(np.arange(len(results)) + width * (len(models) - 1) / 2)
    ax.set_xticklabels([r.split(" (")[0] for r in results["protocol"]], fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Same models, different test setups")
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="cwru_windows.npz")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--cnn", action="store_true", help="also train the 1D-CNN (needs PyTorch)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--quick", action="store_true", help="fewer trees, faster")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="file names to leave out, e.g. --exclude 197.mat 198.mat 199.mat 200.mat")
    parser.add_argument("--table", default="recordings_table.csv", help="used only with --exclude")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    n_trees = 60 if args.quick else 200

    X, meta = load_windows(args.data)
    if args.exclude:
        table = pd.read_csv(args.table)
        drop_ids = table.loc[table["file"].isin(args.exclude), "recording_id"].tolist()
        keep = ~meta["recording_id"].isin(drop_ids).to_numpy()
        print(f"[data] EXCLUDING {len(drop_ids)} recordings {args.exclude}: {(~keep).sum():,} windows removed")
        print("       (any result from this run must say that these records were left out)")
        X, meta = X[keep], meta[keep].reset_index(drop=True)
    y = meta["label"].to_numpy()
    print(f"[data] {len(X):,} windows, classes: {dict(meta['label'].value_counts())}")

    features = build_feature_table(X, meta)
    all_cols = list(features.columns)
    basic_cols = basic_feature_names(all_cols)
    physics_cols = all_cols
    # 'Scale-free' = physics features WITHOUT the three columns that simply measure how big the
    # vibration is (RMS, peak, peak-to-peak). Bigger faults shake harder, so these 3 columns can
    # make the model confuse "bigger fault" with "different fault".
    scale_free_cols = [c for c in physics_cols if c not in ("t_rms", "t_peak", "t_peak_to_peak")]
    # 'Defect-only' = ONLY the 6 envelope-peak columns at BPFO / BPFI / BSF (and their doubles).
    # These describe WHERE the repeating hits happen, not how strong or how spiky the signal is.
    defect_only_cols = [c for c in physics_cols if c.startswith("e_")]
    print(f"[features] basic = {len(basic_cols)}, physics = {len(physics_cols)}, "
          f"scale-free = {len(scale_free_cols)}, defect-only = {len(defect_only_cols)} columns")

    protocols, fold_names = make_protocols(meta)
    rows = []
    confusion_store = {}
    for name, folds in protocols.items():
        print(f"\n=== {name}  ({len(folds)} fold(s)) ===")
        row = {"protocol": name}
        for model_name, cols in [("RF_basic", basic_cols), ("RF_physics", physics_cols),
                                 ("RF_scale_free", scale_free_cols), ("RF_defect_only", defect_only_cols)]:
            accs, f1s, true, pred = evaluate_forest(features, y, folds, cols, n_trees, fold_names.get(name))
            row[model_name + "_accuracy"] = pretty(accs)
            row[model_name + "_macroF1"] = pretty(f1s)
            row[model_name + "_acc_value"] = float(np.mean(accs)) if accs else 0.0
            confusion_store[(name, model_name)] = (true, pred)
            print(f"  {model_name:14s} accuracy {pretty(accs)}   macro-F1 {pretty(f1s)}")
            if not name.startswith("1."):
                print_confusion(true, pred)
        if args.cnn:
            result = evaluate_cnn(X, y, folds, args.epochs)
            if result:
                accs, f1s = result
                row["CNN_accuracy"] = pretty(accs)
                row["CNN_macroF1"] = pretty(f1s)
                row["CNN_acc_value"] = float(np.mean(accs)) if accs else 0.0
                print(f"  {'CNN':11s} accuracy {pretty(accs)}   macro-F1 {pretty(f1s)}")
        rows.append(row)

    results = pd.DataFrame(rows)
    shown = results[[c for c in results.columns if not c.endswith("_value")]]
    shown.to_csv(os.path.join(args.out, "results_table.csv"), index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n================ RESULTS TABLE ================")
    print(shown.to_string(index=False))

    # Charts
    plot_results(results, os.path.join(args.out, "chart_protocol_comparison.png"))
    plot_envelope_examples(X, meta, args.out)
    for key in confusion_store:
        if key[1] == "RF_physics" and (key[0].startswith("2.") or key[0].startswith("3.")):
            true, pred = confusion_store[key]
            short = "cross_load" if key[0].startswith("2.") else "cross_severity"
            plot_confusion(true, pred, f"{short}, physics features",
                           os.path.join(args.out, f"confusion_{short}.png"))

    # Final model for the app (trained on ALL windows)
    model = RandomForestClassifier(n_estimators=n_trees, class_weight="balanced", n_jobs=-1, random_state=SEED)
    model.fit(features[physics_cols], y)
    joblib.dump({"model": model, "columns": physics_cols}, os.path.join(args.out, "cwru_rf_model.joblib"))

    importance = pd.Series(model.feature_importances_, index=physics_cols).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    importance.plot.barh(ax=ax, color="#337ab7")
    ax.set_title("Random Forest: which features matter")
    plt.tight_layout()
    fig.savefig(os.path.join(args.out, "chart_feature_importance.png"), dpi=130)
    plt.close(fig)

    print(f"\nDone. Charts, tables and the model are in the '{args.out}' folder.")
    print("Look at: results_table.csv, chart_protocol_comparison.png, envelope_examples.png")


if __name__ == "__main__":
    main()
