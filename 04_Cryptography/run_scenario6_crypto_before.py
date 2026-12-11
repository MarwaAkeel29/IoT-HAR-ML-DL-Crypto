import os
import io
import time
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from cryptography.hazmat.primitives.asymmetric import dh
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


# ok so first setting up the folder paths so it grabs our team private csv from 02_ML_Testing
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "02_ML_Testing"))
PRIVATE_CSV = os.path.join(ML_DIR, "private_data", "our_team_sensor_logger_final.csv")

# just in case the file is in the same folder
if not os.path.exists(PRIVATE_CSV):
    PRIVATE_CSV = os.path.join(BASE_DIR, "our_team_sensor_logger_final.csv")

# creating folders to save our encrypted files and the final csv + chart
ENC_DIR = os.path.join(BASE_DIR, "encrypted_artifacts")
OUT_DIR = os.path.join(BASE_DIR, "outputs_crypto")
os.makedirs(ENC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# our same 14 shared activity labels
LABELS = [
    "SITTING", "WALKING", "RUNNING", "SLEEPING", "IN_CLASS", "IN_A_CAR",
    "AT_HOME", "PHONE_IN_POCKET", "SURFING_THE_INTERNET", "COMPUTER_WORK",
    "AT_SCHOOL", "PHONE_IN_HAND", "PHONE_IN_BAG", "PHONE_ON_TABLE"
]

IGNORE_COLS = {
    "datetime", "timestamp", "time", "seconds_elapsed",
    "date", "recording_time", "participant", "user", "uuid", "activity"
}


def run_diffie_hellman_exchange():
    # Step 1: Diffie-Hellman key exchange (just like our lecture notes!)
    # Alice = Sensor Logger phone app, Bob = our ML server
    print("Running Diffie-Hellman key exchange between Alice (IoT Device) and Bob (ML Server)...")
    t0 = time.perf_counter()

    # agreeing on public parameters p and g (using 1024-bit so it runs fast on laptop)
    parameters = dh.generate_parameters(generator=2, key_size=1024)

    # Alice and Bob each pick their own private key and make their public key
    alice_private = parameters.generate_private_key()
    alice_public = alice_private.public_key()

    bob_private = parameters.generate_private_key()
    bob_public = bob_private.public_key()

    # both sides compute the shared secret using the other person's public key
    alice_shared = alice_private.exchange(bob_public)
    bob_shared = bob_private.exchange(alice_public)

    # double checking that both got the exact same secret
    assert alice_shared == bob_shared, "DH shared secrets didnt match!"
    dh_time_ms = round((time.perf_counter() - t0) * 1000, 2)
    print(f"DH exchange done in {dh_time_ms} ms — both sides got the exact same shared secret!")

    # Step 2: turning the raw DH shared secret into proper 32-byte keys using HKDF-SHA256
    aes_key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=b"iot-har-aes256gcm-key",
    ).derive(alice_shared)

    # Fernet needs a URL-safe base64 encoded 32-byte key
    fernet_raw = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=b"iot-har-fernet-key",
    ).derive(alice_shared)
    fernet_key = base64.urlsafe_b64encode(fernet_raw)

    return aes_key, fernet_key, dh_time_ms


def prepare_xy(df):
    # cleaning column names and picking only our 14 labels and numeric sensor columns
    df.columns = df.columns.str.strip()
    label_cols = [f"label:{l}" if f"label:{l}" in df.columns else l for l in LABELS]
    label_cols = [c for c in label_cols if c in df.columns]

    feature_cols = [
        c for c in df.columns
        if c not in IGNORE_COLS and c not in label_cols and not c.startswith("label:")
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    X = df[feature_cols].copy()
    Y = df[label_cols].fillna(0).astype(int).copy()
    return X, Y


def train_and_score(X, Y, dp_epsilon=None):
    # splitting 80/20 just like Scenario 2 so we can compare easily
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.20, random_state=42
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    # if we are testing Differential Privacy, add Laplace noise to the training features
    # lower epsilon = more noise (more privacy, less accuracy)
    if dp_epsilon is not None:
        rng = np.random.default_rng(42)
        col_std = np.std(X_train_imp, axis=0) + 1e-6
        noise_scale = col_std / dp_epsilon
        noise = rng.laplace(loc=0.0, scale=noise_scale, size=X_train_imp.shape)
        X_train_imp = X_train_imp + noise

    # training a fast Random Forest on the 14 labels
    t0 = time.perf_counter()
    clf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    clf.fit(X_train_imp, Y_train)
    Y_pred = clf.predict(X_test_imp)
    ml_time_sec = round(time.perf_counter() - t0, 2)

    return {
        "Label_Accuracy": round(float((Y_test.values == Y_pred).mean()), 4),
        "Exact_Subset_Accuracy": round(float(accuracy_score(Y_test, Y_pred)), 4),
        "Precision": round(float(precision_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
        "Recall": round(float(recall_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
        "Micro_F1": round(float(f1_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
        "ML_Train_Time_Sec": ml_time_sec,
    }


def main():
    assert os.path.exists(PRIVATE_CSV), f"Missing private dataset: {PRIVATE_CSV}"
    print(f"Loaded dataset path: {PRIVATE_CSV}")

    # reading raw csv bytes once so we can encrypt it properly
    with open(PRIVATE_CSV, "rb") as f:
        raw_csv_bytes = f.read()
    raw_kb = round(len(raw_csv_bytes) / 1024, 1)

    # doing the Diffie-Hellman handshake first to get our keys
    aes_key, fernet_key, dh_time_ms = run_diffie_hellman_exchange()

    results = []

    # --- 1. Plaintext Baseline (no crypto at all) ---
    print("\n[1/6] Running Plaintext Baseline...")
    df_plain = pd.read_csv(io.BytesIO(raw_csv_bytes))
    X_plain, Y_plain = prepare_xy(df_plain)
    m_plain = train_and_score(X_plain, Y_plain)
    results.append({
        "Condition": "Plaintext Baseline",
        "Encrypt_ms": 0.0,
        "Decrypt_ms": 0.0,
        "File_Size_KB": raw_kb,
        **m_plain
    })

    # --- 2. DH + Fernet (encrypt to disk, then decrypt in RAM only) ---
    print("[2/6] Running DH + Fernet (In-Memory Decryption)...")
    fernet = Fernet(fernet_key)

    t0 = time.perf_counter()
    fernet_token = fernet.encrypt(raw_csv_bytes)
    enc_ms = round((time.perf_counter() - t0) * 1000, 2)

    fernet_enc_path = os.path.join(ENC_DIR, "sensor_data_fernet.enc")
    with open(fernet_enc_path, "wb") as f:
        f.write(fernet_token)

    t0 = time.perf_counter()
    with open(fernet_enc_path, "rb") as f:
        decrypted_fernet_bytes = fernet.decrypt(f.read())
    dec_ms = round((time.perf_counter() - t0) * 1000, 2)

    # loading directly from RAM using BytesIO so plaintext never touches the disk
    df_fernet = pd.read_csv(io.BytesIO(decrypted_fernet_bytes))
    X_f, Y_f = prepare_xy(df_fernet)
    m_fernet = train_and_score(X_f, Y_f)
    results.append({
        "Condition": "DH + Fernet (In-Memory)",
        "Encrypt_ms": enc_ms,
        "Decrypt_ms": dec_ms,
        "File_Size_KB": round(len(fernet_token) / 1024, 1),
        **m_fernet
    })

    # --- 3. DH + AES-256-GCM (encrypt to disk, then decrypt in RAM only) ---
    print("[3/6] Running DH + AES-256-GCM (In-Memory Decryption)...")
    aesgcm = AESGCM(aes_key)
    nonce = os.urandom(12)  # standard 96-bit random nonce for GCM

    t0 = time.perf_counter()
    aes_ct = aesgcm.encrypt(nonce, raw_csv_bytes, None)
    enc_ms = round((time.perf_counter() - t0) * 1000, 2)

    aes_enc_path = os.path.join(ENC_DIR, "sensor_data_aes256gcm.enc")
    with open(aes_enc_path, "wb") as f:
        f.write(nonce + aes_ct)

    t0 = time.perf_counter()
    with open(aes_enc_path, "rb") as f:
        blob = f.read()
    decrypted_aes_bytes = aesgcm.decrypt(blob[:12], blob[12:], None)
    dec_ms = round((time.perf_counter() - t0) * 1000, 2)

    df_aes = pd.read_csv(io.BytesIO(decrypted_aes_bytes))
    X_a, Y_a = prepare_xy(df_aes)
    m_aes = train_and_score(X_a, Y_a)
    results.append({
        "Condition": "DH + AES-256-GCM (In-Memory)",
        "Encrypt_ms": enc_ms,
        "Decrypt_ms": dec_ms,
        "File_Size_KB": round(len(nonce + aes_ct) / 1024, 1),
        **m_aes
    })

    # --- 4, 5, 6. Differential Privacy Noise (testing eps = 10, 5, 1) ---
    for idx, eps in enumerate([10.0, 5.0, 1.0], start=4):
        print(f"[{idx}/6] Running Differential Privacy (epsilon={eps})...")
        m_dp = train_and_score(X_plain, Y_plain, dp_epsilon=eps)
        results.append({
            "Condition": f"Diff. Privacy (eps={eps})",
            "Encrypt_ms": 0.0,
            "Decrypt_ms": 0.0,
            "File_Size_KB": raw_kb,
            **m_dp
        })

    # saving the full comparison table to CSV
    res_df = pd.DataFrame(results)
    csv_out = os.path.join(OUT_DIR, "Scenario6_Crypto_Before_Results.csv")
    res_df.to_csv(csv_out, index=False)

    print("\n=== Scenario 6 Results: Crypto BEFORE ML/DL (Marwa) ===")
    print(res_df.to_string(index=False))

    # plotting accuracy impact (left) and crypto speed/size overhead (right)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    labels_x = ["Plaintext", "DH+Fernet", "DH+AES-GCM", "DP (e=10)", "DP (e=5)", "DP (e=1)"]
    x = np.arange(len(labels_x))
    w = 0.36

    b1 = ax1.bar(x - w / 2, res_df["Micro_F1"], w, label="Micro F1", color="#2563EB")
    b2 = ax1.bar(x + w / 2, res_df["Label_Accuracy"], w, label="Label Acc", color="#0D9488")
    ax1.set_ylim(0, 1.12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_x, rotation=20, ha="right")
    ax1.set_ylabel("Score")
    ax1.set_title("Scenario 6: Accuracy Impact (Crypto & DP Before ML)")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{bar.get_height():.2f}", ha="center", fontsize=8)

    # right chart: comparing Fernet vs AES-256-GCM encryption & decryption latency
    c_names = ["DH + Fernet", "DH + AES-256-GCM"]
    enc_vals = [results[1]["Encrypt_ms"], results[2]["Encrypt_ms"]]
    dec_vals = [results[1]["Decrypt_ms"], results[2]["Decrypt_ms"]]
    cx = np.arange(len(c_names))

    cb1 = ax2.bar(cx - 0.18, enc_vals, 0.35, label="Encrypt (ms)", color="#7C3AED")
    cb2 = ax2.bar(cx + 0.18, dec_vals, 0.35, label="Decrypt (ms)", color="#EA580C")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(c_names)
    ax2.set_ylabel("Time (milliseconds)")
    ax2.set_title("Crypto Overhead: Fernet vs. AES-256-GCM")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (cb1, cb2):
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     f"{bar.get_height():.1f} ms", ha="center", fontsize=8.5)

    plt.tight_layout()
    chart_out = os.path.join(OUT_DIR, "Scenario6_Privacy_Utility_Chart.png")
    plt.savefig(chart_out, dpi=200)
    plt.close(fig)

    print(f"\nSaved CSV   : {csv_out}")
    print(f"Saved chart : {chart_out}")
    print(f"Saved .enc  : {fernet_enc_path} | {aes_enc_path}")


if __name__ == "__main__":
    main()