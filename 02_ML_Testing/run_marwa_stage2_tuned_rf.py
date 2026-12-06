import os
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_CSV = os.path.join(BASE_DIR, "public_data", "extrasensory_14labels_clean.csv")
PRIVATE_CSV = os.path.join(BASE_DIR, "private_data", "our_team_sensor_logger_final.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs_stage2")

MAX_PUBLIC_ROWS = 40000
RANDOM_STATE = 42


def build_label_matrix(df: pd.DataFrame) -> pd.DataFrame:
    existing_labels = [c for c in df.columns if c.startswith("label:")]
    assert len(existing_labels) > 0, "Expected 'label:*' columns in dataset."
    out = pd.DataFrame(index=df.index)
    for col in existing_labels:
        out[col] = (pd.to_numeric(df[col], errors="coerce").fillna(0) > 0).astype(int)
    return out


def extract_sensor_features(df: pd.DataFrame) -> list:
    excluded = {
        "participant",
        "user",
        "uuid",
        "activity",
        "datetime",
        "timestamp",
        "time",
        "seconds_elapsed",
        "date",
        "recording_time",
    }
    return [
        c for c in df.columns
        if c not in excluded
        and not c.startswith("label:")
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def get_positive_probs(clf: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """Extract P(y=1) matrix of shape (n_samples, n_labels) from multi-output RF."""
    proba_list = clf.predict_proba(X)
    n_samples = X.shape[0]
    n_labels = len(proba_list)
    probs = np.zeros((n_samples, n_labels), dtype=float)
    for idx, arr in enumerate(proba_list):
        if arr.shape[1] == 2:
            probs[:, idx] = arr[:, 1]
        else:
            # Handle rare edge case where only one class appeared in training
            only_class = clf.classes_[idx][0]
            probs[:, idx] = 1.0 if only_class == 1 else 0.0
    return probs


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, label_names: list, model_tag: str, split_name: str):
    subset_acc = accuracy_score(y_true, y_pred)
    label_acc = float((y_true == y_pred).mean())
    micro_prec = precision_score(y_true, y_pred, average="micro", zero_division=0)
    micro_rec = recall_score(y_true, y_pred, average="micro", zero_division=0)
    micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)

    per_label_f1 = {
        lbl: round(float(f1_score(y_true[:, i], y_pred[:, i], zero_division=0)), 4)
        for i, lbl in enumerate(label_names)
    }

    print(f"\n[{model_tag}] --- {split_name} ---")
    print(f"  Label-wise Accuracy : {label_acc:.4f}")
    print(f"  Exact Subset Acc    : {subset_acc:.4f}")
    print(f"  Micro Precision     : {micro_prec:.4f}")
    print(f"  Micro Recall        : {micro_rec:.4f}")
    print(f"  Micro F1-Score      : {micro_f1:.4f}")

    row = {
        "Model_Version": model_tag,
        "Dataset_Split": split_name,
        "Label_Accuracy": round(label_acc, 4),
        "Exact_Subset_Acc": round(subset_acc, 4),
        "Precision": round(micro_prec, 4),
        "Recall": round(micro_rec, 4),
        "Micro_F1": round(micro_f1, 4),
    }
    return row, per_label_f1


def plot_before_after_private(base_row: dict, tuned_row: dict, out_path: str, best_thresh: float):
    metrics = ["Label_Accuracy", "Exact_Subset_Acc", "Precision", "Recall", "Micro_F1"]
    x = np.arange(len(metrics))
    width = 0.35

    base_vals = [base_row[m] for m in metrics]
    tuned_vals = [tuned_row[m] for m in metrics]

    fig, ax = plt.subplots(figsize=(9, 5))
    rects1 = ax.bar(x - width / 2, base_vals, width, label="Stage 1: Baseline RF (Default)")
    rects2 = ax.bar(x + width / 2, tuned_vals, width, label=f"Stage 2: Tuned RF (thresh={best_thresh:.2f})")

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.set_title("Marwa — Random Forest Optimization on Combined Private CSV")
    ax.set_xticks(x)
    ax.set_xticklabels(["Label Acc", "Subset Acc", "Precision", "Recall", "Micro F1"])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_label_before_after(f1_base: dict, f1_tuned: dict, out_path: str):
    labels = list(f1_base.keys())
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.bar(x - width / 2, [f1_base[l] for l in labels], width, label="Baseline RF (Private)")
    ax.bar(x + width / 2, [f1_tuned[l] for l in labels], width, label="Tuned RF (Private)")

    ax.set_ylabel("F1-Score")
    ax.set_ylim(0, 1.08)
    ax.set_title("Marwa — Per-Label F1 Improvement on Combined Private CSV (14 Activities)")
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("label:", "") for l in labels], rotation=35, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    assert os.path.exists(PUBLIC_CSV), f"Public CSV not found: {PUBLIC_CSV}"
    assert os.path.exists(PRIVATE_CSV), f"Private CSV not found: {PRIVATE_CSV}"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pub_raw = pd.read_csv(PUBLIC_CSV)
    priv_raw = pd.read_csv(PRIVATE_CSV)
    pub_raw.columns = pub_raw.columns.str.strip()
    priv_raw.columns = priv_raw.columns.str.strip()

    pub_labels_df = build_label_matrix(pub_raw)
    priv_labels_df = build_label_matrix(priv_raw)
    shared_labels = [c for c in priv_labels_df.columns if c in pub_labels_df.columns]

    pub_feat_cols = extract_sensor_features(pub_raw)
    priv_feat_cols = extract_sensor_features(priv_raw)
    shared_features = [c for c in priv_feat_cols if c in pub_feat_cols]

    priv_work = priv_raw[shared_features].apply(pd.to_numeric, errors="coerce")
    priv_y_df = priv_labels_df[shared_labels].copy()
    valid_priv = priv_work.notna().all(axis=1) & (priv_y_df.sum(axis=1) > 0)
    X_priv = priv_work.loc[valid_priv].values
    y_priv = priv_y_df.loc[valid_priv].values

    pub_work = pub_raw[shared_features].apply(pd.to_numeric, errors="coerce")
    pub_y_df = pub_labels_df[shared_labels].copy()
    valid_pub = pub_work.notna().all(axis=1) & (pub_y_df.sum(axis=1) > 0)
    pub_work = pub_work.loc[valid_pub].reset_index(drop=True)
    pub_y_df = pub_y_df.loc[valid_pub].reset_index(drop=True)

    if len(pub_work) > MAX_PUBLIC_ROWS:
        idx = pub_work.sample(n=MAX_PUBLIC_ROWS, random_state=RANDOM_STATE).index
        pub_work = pub_work.loc[idx].reset_index(drop=True)
        pub_y_df = pub_y_df.loc[idx].reset_index(drop=True)

    X_pub = pub_work.values
    y_pub = pub_y_df.values

    # 80% public train, 20% public holdout test
    X_train_full, X_test_pub, y_train_full, y_test_pub = train_test_split(
        X_pub, y_pub, test_size=0.20, random_state=RANDOM_STATE
    )
    # Split 15% of public train for threshold tuning (keeps private data 100% untouched)
    X_train_sub, X_val_pub, y_train_sub, y_val_pub = train_test_split(
        X_train_full, y_train_full, test_size=0.15, random_state=RANDOM_STATE
    )

    # ------------------------------------------------------------------
    # 1. Stage 1 Baseline RF
    # ------------------------------------------------------------------
    print("Training Stage 1 Baseline Random Forest...")
    t0 = time.time()
    rf_base = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf_base.fit(X_train_full, y_train_full)
    print(f"Baseline RF trained in {time.time() - t0:.2f}s.")

    row_base_pub, _ = evaluate_predictions(
        y_test_pub, rf_base.predict(X_test_pub), shared_labels, "Baseline_RF", "Public 20% Test"
    )
    row_base_priv, f1_base_priv = evaluate_predictions(
        y_priv, rf_base.predict(X_priv), shared_labels, "Baseline_RF", "Combined Private CSV"
    )

    # ------------------------------------------------------------------
    # 2. Stage 2 Regularized & Balanced RF + Threshold Tuning
    # ------------------------------------------------------------------
    print("\nTraining Stage 2 Tuned Random Forest (regularized + balanced)...")
    t1 = time.time()
    rf_tuned = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_tuned.fit(X_train_sub, y_train_sub)
    print(f"Tuned RF trained in {time.time() - t1:.2f}s.")

    # Find best probability threshold on public validation split
    val_probs = get_positive_probs(rf_tuned, X_val_pub)
    best_thresh, best_val_f1 = 0.50, -1.0
    for thresh in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        val_pred = (val_probs >= thresh).astype(int)
        score = f1_score(y_val_pub, val_pred, average="micro", zero_division=0)
        if score > best_val_f1:
            best_val_f1 = score
            best_thresh = thresh
    print(f"Selected probability threshold on public validation split: {best_thresh:.2f} (Val Micro F1: {best_val_f1:.4f})")

    pub_probs = get_positive_probs(rf_tuned, X_test_pub)
    priv_probs = get_positive_probs(rf_tuned, X_priv)

    row_tuned_pub, _ = evaluate_predictions(
        y_test_pub, (pub_probs >= best_thresh).astype(int), shared_labels, "Tuned_RF", "Public 20% Test"
    )
    row_tuned_priv, f1_tuned_priv = evaluate_predictions(
        y_priv, (priv_probs >= best_thresh).astype(int), shared_labels, "Tuned_RF", "Combined Private CSV"
    )

    results_df = pd.DataFrame([row_base_pub, row_base_priv, row_tuned_pub, row_tuned_priv])
    csv_out = os.path.join(OUTPUT_DIR, "Stage2_Marwa_RF_Comparison.csv")
    results_df.to_csv(csv_out, index=False)

    bar_out = os.path.join(OUTPUT_DIR, "Stage2_Marwa_Before_After_Private.png")
    lbl_out = os.path.join(OUTPUT_DIR, "Stage2_Marwa_PerLabel_Before_After.png")

    plot_before_after_private(row_base_priv, row_tuned_priv, bar_out, best_thresh)
    plot_per_label_before_after(f1_base_priv, f1_tuned_priv, lbl_out)

    print(f"\nSaved CSV  : {csv_out}")
    print(f"Saved chart: {bar_out}")
    print(f"Saved chart: {lbl_out}")


if __name__ == "__main__":
    main()