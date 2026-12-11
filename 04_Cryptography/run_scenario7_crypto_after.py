import os
import json
import time
import base64
import hashlib
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from cryptography.hazmat.primitives.asymmetric import dh
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag


# ok setting up all folder paths so it finds our saved 1D-CNN .pt models and results csv
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

DL_MODEL_DIR = os.path.join(REPO_DIR, "03_Deep_Learning", "saved_models")
DL_OUT_DIR = os.path.join(REPO_DIR, "03_Deep_Learning", "outputs_scenario5")
PRIVATE_CSV = os.path.join(REPO_DIR, "02_ML_Testing", "private_data", "our_team_sensor_logger_final.csv")

ENC_DIR = os.path.join(BASE_DIR, "encrypted_artifacts")
OUT_DIR = os.path.join(BASE_DIR, "outputs_crypto")
os.makedirs(ENC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

LABELS = [
    "SITTING", "WALKING", "RUNNING", "SLEEPING", "IN_CLASS", "IN_A_CAR",
    "AT_HOME", "PHONE_IN_POCKET", "SURFING_THE_INTERNET", "COMPUTER_WORK",
    "AT_SCHOOL", "PHONE_IN_HAND", "PHONE_IN_BAG", "PHONE_ON_TABLE"
]
IGNORE_COLS = {
    "datetime", "timestamp", "time", "seconds_elapsed",
    "date", "recording_time", "participant", "user", "uuid", "activity"
}


def sha256_bytes(data: bytes) -> str:
    # quick helper to get the SHA-256 hash of any file's bytes
    return hashlib.sha256(data).hexdigest()


def run_diffie_hellman_exchange():
    # same Diffie-Hellman handshake as Scenario 6 so Alice and Bob agree on a shared secret
    print("Running Diffie-Hellman key exchange for Scenario 7 (Crypto AFTER ML/DL)...")
    t0 = time.perf_counter()

    parameters = dh.generate_parameters(generator=2, key_size=1024)
    alice_priv = parameters.generate_private_key()
    bob_priv = parameters.generate_private_key()

    alice_shared = alice_priv.exchange(bob_priv.public_key())
    bob_shared = bob_priv.exchange(alice_priv.public_key())
    assert alice_shared == bob_shared, "DH shared secrets didnt match!"

    dh_ms = round((time.perf_counter() - t0) * 1000, 2)
    print(f"DH handshake done in {dh_ms} ms — both sides got the same secret!")

    # deriving separate 32-byte keys for AES-256-GCM and Fernet using HKDF-SHA256
    aes_key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=b"iot-har-scenario7-aes256gcm",
    ).derive(alice_shared)

    fernet_raw = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=b"iot-har-scenario7-fernet",
    ).derive(alice_shared)
    fernet_key = base64.urlsafe_b64encode(fernet_raw)

    return aes_key, fernet_key, dh_ms


def make_classical_pkl_if_needed():
    # making a quick Random Forest .pkl model so we can test crypto on BOTH .pkl and .pt models
    pkl_path = os.path.join(OUT_DIR, "Marwa_RF_Local_Model.pkl")
    if os.path.exists(pkl_path):
        return pkl_path

    if not os.path.exists(PRIVATE_CSV):
        return None

    print("Training a quick Random Forest (.pkl) model so we have both .pkl and .pt artifacts...")
    df = pd.read_csv(PRIVATE_CSV)
    df.columns = df.columns.str.strip()

    label_cols = [f"label:{l}" if f"label:{l}" in df.columns else l for l in LABELS]
    label_cols = [c for c in label_cols if c in df.columns]
    feat_cols = [
        c for c in df.columns
        if c not in IGNORE_COLS and c not in label_cols and not c.startswith("label:")
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    X = SimpleImputer(strategy="median").fit_transform(df[feat_cols])
    Y = df[label_cols].fillna(0).astype(int)

    rf = RandomForestClassifier(n_estimators=25, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X, Y)

    with open(pkl_path, "wb") as f:
        pickle.dump(rf, f)
    print(f"Saved classical ML model to: {pkl_path}")
    return pkl_path


def test_tamper_detection(ciphertext: bytes, scheme: str, cipher_obj, expected_hash: str):
    # flipping 1 single byte in the middle of the encrypted file to simulate an attacker tampering with it
    tampered = bytearray(ciphertext)
    mid = len(tampered) // 2
    tampered[mid] ^= 0xFF
    tampered_bytes = bytes(tampered)

    # Check 1: does SHA-256 catch the modified file?
    sha_caught = (sha256_bytes(tampered_bytes) != expected_hash)

    # Check 2: does the authenticated cipher (Fernet HMAC or AES-GCM tag) reject it?
    crypto_caught = False
    try:
        if scheme == "Fernet":
            cipher_obj.decrypt(tampered_bytes)
        else:
            cipher_obj.decrypt(tampered_bytes[:12], tampered_bytes[12:], None)
    except (InvalidToken, InvalidTag, Exception):
        crypto_caught = True

    return sha_caught, crypto_caught


def main():
    # gathering all our target artifacts (.pt deep learning models, .pkl classical model, and results .csv)
    target_files = []

    pt_local = os.path.join(DL_MODEL_DIR, "Scenario5_Marwa_1d_cnn_Private80_20.pt")
    pt_cross = os.path.join(DL_MODEL_DIR, "Scenario5_Marwa_1d_cnn_PublicToPrivate.pt")
    res_csv = os.path.join(DL_OUT_DIR, "Scenario5_Results_Marwa_1d_cnn.csv")

    for label, path in [
        ("1D-CNN Local (.pt)", pt_local),
        ("1D-CNN Cross-App (.pt)", pt_cross),
        ("Scenario 5 Results (.csv)", res_csv),
    ]:
        if os.path.exists(path):
            target_files.append((label, path))

    pkl_path = make_classical_pkl_if_needed()
    if pkl_path and os.path.exists(pkl_path):
        target_files.append(("Random Forest (.pkl)", pkl_path))

    assert len(target_files) > 0, "No model or CSV artifacts found to encrypt!"

    # Step 1: Diffie-Hellman key exchange
    aes_key, fernet_key, dh_ms = run_diffie_hellman_exchange()
    fernet = Fernet(fernet_key)
    aesgcm = AESGCM(aes_key)

    rows = []
    manifest = {
        "scenario": "Scenario 7: Crypto AFTER ML/DL (DH + Fernet & AES-256-GCM + SHA-256)",
        "member": "Marwa",
        "dh_handshake_ms": dh_ms,
        "artifacts": []
    }

    print(f"\nProtecting {len(target_files)} artifacts with both Fernet and AES-256-GCM...")

    for label, fpath in target_files:
        fname = os.path.basename(fpath)
        with open(fpath, "rb") as f:
            raw_bytes = f.read()

        orig_kb = round(len(raw_bytes) / 1024, 2)
        orig_sha = sha256_bytes(raw_bytes)

        # --- Method A: DH + Fernet ---
        t0 = time.perf_counter()
        f_ct = fernet.encrypt(raw_bytes)
        f_enc_ms = round((time.perf_counter() - t0) * 1000, 3)

        f_enc_path = os.path.join(ENC_DIR, f"{fname}.fernet.enc")
        with open(f_enc_path, "wb") as f:
            f.write(f_ct)

        t0 = time.perf_counter()
        f_dec = fernet.decrypt(f_ct)
        f_dec_ms = round((time.perf_counter() - t0) * 1000, 3)

        f_verified = (sha256_bytes(f_dec) == orig_sha)
        f_ct_sha = sha256_bytes(f_ct)
        f_sha_tamper, f_tag_tamper = test_tamper_detection(f_ct, "Fernet", fernet, f_ct_sha)

        rows.append({
            "Artifact": label,
            "Scheme": "DH + Fernet",
            "Orig_Size_KB": orig_kb,
            "Enc_Size_KB": round(len(f_ct) / 1024, 2),
            "Encrypt_ms": f_enc_ms,
            "Decrypt_ms": f_dec_ms,
            "SHA256_Match": "PASS" if f_verified else "FAIL",
            "Tamper_Test": "DETECTED" if (f_sha_tamper and f_tag_tamper) else "MISSED",
        })

        # --- Method B: DH + AES-256-GCM ---
        nonce = os.urandom(12)
        t0 = time.perf_counter()
        a_ct = nonce + aesgcm.encrypt(nonce, raw_bytes, None)
        a_enc_ms = round((time.perf_counter() - t0) * 1000, 3)

        a_enc_path = os.path.join(ENC_DIR, f"{fname}.aes256gcm.enc")
        with open(a_enc_path, "wb") as f:
            f.write(a_ct)

        t0 = time.perf_counter()
        a_dec = aesgcm.decrypt(a_ct[:12], a_ct[12:], None)
        a_dec_ms = round((time.perf_counter() - t0) * 1000, 3)

        a_verified = (sha256_bytes(a_dec) == orig_sha)
        a_ct_sha = sha256_bytes(a_ct)
        a_sha_tamper, a_tag_tamper = test_tamper_detection(a_ct, "AES-256-GCM", aesgcm, a_ct_sha)

        rows.append({
            "Artifact": label,
            "Scheme": "DH + AES-256-GCM",
            "Orig_Size_KB": orig_kb,
            "Enc_Size_KB": round(len(a_ct) / 1024, 2),
            "Encrypt_ms": a_enc_ms,
            "Decrypt_ms": a_dec_ms,
            "SHA256_Match": "PASS" if a_verified else "FAIL",
            "Tamper_Test": "DETECTED" if (a_sha_tamper and a_tag_tamper) else "MISSED",
        })

        manifest["artifacts"].append({
            "artifact_label": label,
            "filename": fname,
            "orig_size_kb": orig_kb,
            "original_sha256": orig_sha,
            "fernet_enc_sha256": f_ct_sha,
            "aes256gcm_enc_sha256": a_ct_sha,
            "tamper_simulation_caught": bool(f_sha_tamper and f_tag_tamper and a_sha_tamper and a_tag_tamper),
        })

    # saving the results table and the SHA-256 integrity manifest
    res_df = pd.DataFrame(rows)
    csv_out = os.path.join(OUT_DIR, "Scenario7_Crypto_After_Results.csv")
    res_df.to_csv(csv_out, index=False)

    manifest_out = os.path.join(OUT_DIR, "integrity_manifest.json")
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== Scenario 7 Results: Crypto AFTER ML/DL (Marwa) ===")
    print(res_df.to_string(index=False))

    # plotting encryption/decryption latency and encrypted file size comparison
    artifacts_unique = [t[0] for t in target_files]
    f_sub = res_df[res_df["Scheme"] == "DH + Fernet"].set_index("Artifact").loc[artifacts_unique]
    a_sub = res_df[res_df["Scheme"] == "DH + AES-256-GCM"].set_index("Artifact").loc[artifacts_unique]

    x = np.arange(len(artifacts_unique))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # left chart: total encrypt + decrypt time (ms)
    f_tot = f_sub["Encrypt_ms"] + f_sub["Decrypt_ms"]
    a_tot = a_sub["Encrypt_ms"] + a_sub["Decrypt_ms"]

    b1 = ax1.bar(x - w / 2, f_tot, w, label="DH + Fernet", color="#7C3AED")
    b2 = ax1.bar(x + w / 2, a_tot, w, label="DH + AES-256-GCM", color="#0D9488")
    ax1.set_xticks(x)
    ax1.set_xticklabels(artifacts_unique, rotation=15, ha="right")
    ax1.set_ylabel("Total Crypto Time (ms)")
    ax1.set_title("Scenario 7: Encrypt + Decrypt Latency by Artifact")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                     f"{bar.get_height():.1f} ms", ha="center", fontsize=8)

    # right chart: encrypted file size (KB)
    s1 = ax2.bar(x - w / 2, f_sub["Enc_Size_KB"], w, label="Fernet (.enc)", color="#2563EB")
    s2 = ax2.bar(x + w / 2, a_sub["Enc_Size_KB"], w, label="AES-256-GCM (.enc)", color="#EA580C")
    ax2.set_xticks(x)
    ax2.set_xticklabels(artifacts_unique, rotation=15, ha="right")
    ax2.set_ylabel("Encrypted Size (KB)")
    ax2.set_title("Scenario 7: Encrypted Artifact Size Comparison")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (s1, s2):
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                     f"{bar.get_height():.0f} KB", ha="center", fontsize=8)

    plt.tight_layout()
    chart_out = os.path.join(OUT_DIR, "Scenario7_Artifact_Crypto_Overhead.png")
    plt.savefig(chart_out, dpi=200)
    plt.close(fig)

    print(f"\nSaved CSV      : {csv_out}")
    print(f"Saved manifest : {manifest_out}")
    print(f"Saved chart    : {chart_out}")


if __name__ == "__main__":
    main()