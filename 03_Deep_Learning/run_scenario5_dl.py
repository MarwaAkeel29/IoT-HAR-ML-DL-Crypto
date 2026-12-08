import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score



MEMBER_NAME = "Marwa"       # Options: "Marwa", "Ahmad", "Harneet", "Zainab"
MODEL_CHOICE = "1d_cnn"     # Options: "1d_cnn", "mlp", "gru", "resnet_tabular"


# Reproducibility & Training Config
RANDOM_STATE = 42
MAX_PUBLIC_ROWS = 40000
BATCH_SIZE = 128
EPOCHS_PUBLIC = 15
EPOCHS_PRIVATE = 35
LEARNING_RATE = 1e-3

LABELS = [
    "SITTING", "WALKING", "RUNNING", "SLEEPING", "IN_CLASS", "IN_A_CAR",
    "AT_HOME", "PHONE_IN_POCKET", "SURFING_THE_INTERNET", "COMPUTER_WORK",
    "AT_SCHOOL", "PHONE_IN_HAND", "PHONE_IN_BAG", "PHONE_ON_TABLE"
]

IGNORE_COLS = {
    "datetime", "timestamp", "time", "seconds_elapsed",
    "date", "recording_time", "participant", "user", "uuid", "activity"
}

# Resolve paths from 03_Deep_Learning/ (or fallback if run inside 02_ML_Testing/)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "02_ML_Testing"))

PUBLIC_CSV = os.path.join(ML_DIR, "public_data", "extrasensory_14labels_clean.csv")
PRIVATE_CSV = os.path.join(ML_DIR, "private_data", "our_team_sensor_logger_final.csv")

if not os.path.exists(PRIVATE_CSV):
    PUBLIC_CSV = os.path.join(BASE_DIR, "public_data", "extrasensory_14labels_clean.csv")
    PRIVATE_CSV = os.path.join(BASE_DIR, "private_data", "our_team_sensor_logger_final.csv")

OUT_DIR = os.path.join(BASE_DIR, "outputs_scenario5")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 4 DEEP LEARNING ARCHITECTURES (PYTORCH)
# ============================================================
class HAR_1DCNN(nn.Module):
    def __init__(self, in_features: int, num_labels: int):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_labels),
        )

    def forward(self, x):
        x = x.unsqueeze(1)  # (B, 1, F)
        x = self.conv_block(x)
        return self.head(x)


class HAR_MLP(nn.Module):
    def __init__(self, in_features: int, num_labels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_labels),
        )

    def forward(self, x):
        return self.net(x)


class HAR_GRU(nn.Module):
    def __init__(self, in_features: int, num_labels: int, num_steps: int = 4):
        super().__init__()
        self.num_steps = num_steps
        self.step_size = int(np.ceil(in_features / num_steps))
        self.padded_dim = self.num_steps * self.step_size
        self.gru = nn.GRU(
            input_size=self.step_size,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_labels),
        )

    def forward(self, x):
        pad_len = self.padded_dim - x.shape[1]
        if pad_len > 0:
            x = nn.functional.pad(x, (0, pad_len))
        x = x.view(x.shape[0], self.num_steps, self.step_size)
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(x + self.block(x))


class HAR_ResNetTabular(nn.Module):
    def __init__(self, in_features: int, num_labels: int):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.res1 = ResidualBlock(128, dropout=0.25)
        self.res2 = ResidualBlock(128, dropout=0.25)
        self.out_layer = nn.Linear(128, num_labels)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.res1(x)
        x = self.res2(x)
        return self.out_layer(x)


def build_model(choice: str, in_features: int, num_labels: int):
    if choice == "1d_cnn":
        return "1D-CNN", HAR_1DCNN(in_features, num_labels)
    if choice == "mlp":
        return "MLP", HAR_MLP(in_features, num_labels)
    if choice == "gru":
        return "GRU", HAR_GRU(in_features, num_labels)
    if choice == "resnet_tabular":
        return "ResNet-Tabular", HAR_ResNetTabular(in_features, num_labels)
    raise ValueError(f"Unknown MODEL_CHOICE: {choice}")


def train_and_evaluate(X_train_raw, Y_train, X_test_raw, Y_test, model_choice, epochs, device, save_path):
    set_seed(RANDOM_STATE)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(X_train_raw)).astype(np.float32)
    X_test = scaler.transform(imputer.transform(X_test_raw)).astype(np.float32)

    Y_train_f = Y_train.values.astype(np.float32)
    Y_test_i = Y_test.values.astype(int)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train_f))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model_label, model = build_model(model_choice, X_train.shape[1], Y_train_f.shape[1])
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    t0 = time.time()
    model.train()
    for epoch in range(epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
    train_time = round(time.time() - t0, 2)

    torch.save({
        "member": MEMBER_NAME,
        "model_choice": model_choice,
        "in_features": X_train.shape[1],
        "num_labels": Y_train_f.shape[1],
        "state_dict": model.state_dict(),
    }, save_path)

    model.eval()
    with torch.no_grad():
        test_tensor = torch.from_numpy(X_test).to(device)
        probs = torch.sigmoid(model(test_tensor)).cpu().numpy()
        Y_pred = (probs >= 0.5).astype(int)

    metrics = {
        "Label_Accuracy": round(float((Y_test_i == Y_pred).mean()), 4),
        "Exact_Subset_Accuracy": round(float(accuracy_score(Y_test_i, Y_pred)), 4),
        "Precision": round(float(precision_score(Y_test_i, Y_pred, average="micro", zero_division=0)), 4),
        "Recall": round(float(recall_score(Y_test_i, Y_pred, average="micro", zero_division=0)), 4),
        "Micro_F1": round(float(f1_score(Y_test_i, Y_pred, average="micro", zero_division=0)), 4),
        "Train_Time_Sec": train_time,
    }

    per_label_f1 = [
        round(float(f1_score(Y_test_i[:, i], Y_pred[:, i], zero_division=0)), 4)
        for i in range(Y_test_i.shape[1])
    ]
    return model_label, metrics, per_label_f1


def main():
    assert os.path.exists(PUBLIC_CSV), f"Missing public dataset: {PUBLIC_CSV}"
    assert os.path.exists(PRIVATE_CSV), f"Missing private dataset: {PRIVATE_CSV}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{MEMBER_NAME}] Running Scenario 5 Deep Learning ({MODEL_CHOICE}) on device: {device}")

    pub_df = pd.read_csv(PUBLIC_CSV)
    priv_df = pd.read_csv(PRIVATE_CSV)
    pub_df.columns = pub_df.columns.str.strip()
    priv_df.columns = priv_df.columns.str.strip()

    label_cols = [
        f"label:{l}" if (f"label:{l}" in pub_df.columns and f"label:{l}" in priv_df.columns) else l
        for l in LABELS
    ]
    label_cols = [c for c in label_cols if c in pub_df.columns and c in priv_df.columns]
    clean_names = [c.replace("label:", "") for c in label_cols]

    shared_features = [
        c for c in priv_df.columns
        if c in pub_df.columns and c not in IGNORE_COLS and c not in label_cols
        and not c.startswith("label:")
        and pd.api.types.is_numeric_dtype(pub_df[c])
        and pd.api.types.is_numeric_dtype(priv_df[c])
    ]

    if len(pub_df) > MAX_PUBLIC_ROWS:
        pub_df = pub_df.sample(n=MAX_PUBLIC_ROWS, random_state=RANDOM_STATE).reset_index(drop=True)

    X_pub, Y_pub = pub_df[shared_features], pub_df[label_cols].fillna(0).astype(int)
    X_priv, Y_priv = priv_df[shared_features], priv_df[label_cols].fillna(0).astype(int)

    print(f"Shared features: {len(shared_features)} | Shared labels: {len(label_cols)}")
    print(f"Public rows: {len(X_pub):,} | Private rows: {len(X_priv):,}")

    # Split A: Public -> Private (Cross-App comparison vs Scenario 1)
    pt_cross_path = os.path.join(MODEL_DIR, f"Scenario5_{MEMBER_NAME}_{MODEL_CHOICE}_PublicToPrivate.pt")
    model_label, m_cross, f1_cross = train_and_evaluate(
        X_pub, Y_pub, X_priv, Y_priv, MODEL_CHOICE, EPOCHS_PUBLIC, device, pt_cross_path
    )

    # Split B: Private Only 80/20 (Local comparison vs Scenario 2)
    X_tr, X_te, Y_tr, Y_te = train_test_split(X_priv, Y_priv, test_size=0.20, random_state=RANDOM_STATE)
    pt_local_path = os.path.join(MODEL_DIR, f"Scenario5_{MEMBER_NAME}_{MODEL_CHOICE}_Private80_20.pt")
    _, m_local, f1_local = train_and_evaluate(
        X_tr, Y_tr, X_te, Y_te, MODEL_CHOICE, EPOCHS_PRIVATE, device, pt_local_path
    )

    rows = [
        {"Split": "Public -> Private (Cross-App)", "Member": MEMBER_NAME, "Model": model_label, **m_cross},
        {"Split": "Private Only (80/20 Local)", "Member": MEMBER_NAME, "Model": model_label, **m_local},
    ]
    res_df = pd.DataFrame(rows)
    csv_out = os.path.join(OUT_DIR, f"Scenario5_Results_{MEMBER_NAME}_{MODEL_CHOICE}.csv")
    res_df.to_csv(csv_out, index=False)

    print(f"\n=== Scenario 5 Deep Learning Results ({MEMBER_NAME} - {model_label}) ===")
    print(res_df.to_string(index=False))

    # Chart 1: Overall Metrics (Cross-App vs Private Local)
    metric_keys = ["Label_Accuracy", "Exact_Subset_Accuracy", "Precision", "Recall", "Micro_F1"]
    x = np.arange(len(metric_keys))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5))
    b1 = ax.bar(x - width / 2, [m_cross[k] for k in metric_keys], width, label="Public -> Private", color="#2563EB")
    b2 = ax.bar(x + width / 2, [m_local[k] for k in metric_keys], width, label="Private Only (80/20)", color="#0D9488")

    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(f"Scenario 5 Deep Learning ({model_label}) — {MEMBER_NAME}")
    ax.set_xticks(x)
    ax.set_xticklabels(["Label Acc", "Subset Acc", "Precision", "Recall", "Micro F1"])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    chart1_out = os.path.join(OUT_DIR, f"Scenario5_Metrics_{MEMBER_NAME}_{MODEL_CHOICE}.png")
    plt.savefig(chart1_out, dpi=200)
    plt.close(fig)

    # Chart 2: Per-Label F1 Score across 14 Activities
    y_pos = np.arange(len(clean_names))
    h_bar = 0.38

    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    ax.barh(y_pos - h_bar / 2, f1_cross, h_bar, label="Public -> Private", color="#2563EB")
    ax.barh(y_pos + h_bar / 2, f1_local, h_bar, label="Private Only (80/20)", color="#0D9488")

    ax.set_xlim(0, 1.05)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(clean_names)
    ax.set_xlabel("F1 Score")
    ax.set_title(f"Scenario 5 Per-Label F1 ({model_label}) — {MEMBER_NAME}")
    ax.legend()
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    chart2_out = os.path.join(OUT_DIR, f"Scenario5_PerLabel_{MEMBER_NAME}_{MODEL_CHOICE}.png")
    plt.savefig(chart2_out, dpi=200)
    plt.close(fig)

    print(f"\nSaved CSV   : {csv_out}")
    print(f"Saved charts: {chart1_out} | {chart2_out}")
    print(f"Saved models: {pt_cross_path} | {pt_local_path}")


if __name__ == "__main__":
    main()