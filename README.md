# IoT-HAR-ML-DL-Crypto

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Classical%20ML-F7931E?logo=scikitlearn&logoColor=white)
![Cryptography](https://img.shields.io/badge/Crypto-DH%20%7C%20AES--256--GCM%20%7C%20SHA--256-0891B2)

End-to-end **IoT Human Activity Recognition (HAR)** benchmarking and security pipeline built for **CYS6002-20: Securing the Internet of Things**. This project evaluates cross-app domain shift across public (**UCSD ExtraSensory**) and private (**Sensor Logger**) smartphone motion datasets over **14 shared multi-label activities**, benchmarks **4 Classical ML** and **4 PyTorch Deep Learning** models, and protects both raw telemetry and trained artifacts using **Diffie-Hellman + HKDF-SHA256**, **AES-256-GCM vs. Fernet**, **Laplace Differential Privacy**, and **SHA-256 tamper verification**.

---

## Team & Scope

| Member | Role | Assigned Models & Modules |
| :--- | :--- | :--- |
| **Marwa Akeel** | Team Lead | Data Cleaning & Merging, Scenario 1 Random Forest, Stage 2 Tuned RF, Scenario 5 **1D-CNN**, Scenarios 6 & 7 **Cryptography & Privacy** |
| **Zainab Afzal** | Member 02 | Private Data Collection, Scenario 1 Logistic Regression, Scenario 4 Cross-User LOUO, Scenario 5 **ResNet-Tabular** |
| **Harneet Kour** | Member 03 | Private Data Collection, Scenario 1 KNN, Scenario 3 Hybrid Split, Scenario 5 **GRU** |
| **Ahmad Hassan** | Member 04 | Private Data Collection, Scenario 1 Decision Tree, Scenario 2 Local 80/20 Split, Scenario 5 **MLP** |

---

## Repository Structure

```text
IoT-HAR-ML-DL-Crypto/
├── 01_Data_Processing/                # Raw Sensor Logger cleaning & 14-label alignment
├── 02_ML_Testing/
│   ├── build_public_14labels.py       # Harmonizes ExtraSensory onto 14 shared labels
│   ├── run_team_model_stage1.py       # Scenario 1: 4-model Classical ML benchmark
│   ├── run_marwa_stage2_tuned_rf.py   # Stage 2: Regularized & threshold-tuned Random Forest
│   ├── public_data/                   # extrasensory_14labels_clean.csv
│   ├── private_data/                  # our_team_sensor_logger_final.csv
│   ├── outputs_stage1/                # Stage 1 metrics CSVs & comparison charts
│   └── outputs_stage2/                # Stage 2 tuned RF metrics & before/after charts
├── 03_Deep_Learning/
│   ├── run_scenario5_dl.py            # Scenario 5: PyTorch 1D-CNN, MLP, ResNet-Tabular & GRU
│   ├── saved_models/                  # Trained .pt checkpoints (Cross-App & Local 80/20)
│   └── outputs_scenario5/             # Scenario 5 metrics CSVs & per-label charts
├── 04_Cryptography/
│   ├── run_scenario6_crypto_before.py # Scenario 6: DH + AES-256-GCM vs. Fernet (RAM) & Laplace DP
│   ├── run_scenario7_crypto_after.py  # Scenario 7: Model artifact encryption & SHA-256 tamper test
│   ├── encrypted_artifacts/           # AES-256-GCM & Fernet (.enc) telemetry & model files
│   └── outputs_crypto/
│       ├── Scenario6_Crypto_Before_Results.csv
│       ├── Scenario6_Privacy_Utility_Chart.png
│       ├── Scenario7_Crypto_After_Results.csv
│       ├── Scenario7_Artifact_Crypto_Overhead.png
│       ├── Marwa_RF_Local_Model.pkl
│       └── integrity_manifest.json    # Bit-for-bit SHA-256 verification manifest
└── README.md
```

---

## 14 Shared Multi-Label Schema

Both public ExtraSensory and team Sensor Logger recordings are aligned onto the exact same binary (`0/1`) target schema using inertial motion streams (**Accelerometer, Gravity, Gyroscope, Device Orientation**):

`SITTING` · `WALKING` · `RUNNING` · `SLEEPING` · `IN_CLASS` · `IN_A_CAR` · `AT_HOME` · `AT_SCHOOL` · `COMPUTER_WORK` · `SURFING_THE_INTERNET` · `PHONE_IN_POCKET` · `PHONE_IN_HAND` · `PHONE_IN_BAG` · `PHONE_ON_TABLE`

---

## Benchmark Highlights

### Classical Machine Learning — Scenario 1 (Public → Private Shift)

| Model | Owner | Public 20% F1 | Combined Private F1 | Public Subset Acc |
| :--- | :--- | :---: | :---: | :---: |
| **Random Forest** | Marwa | **0.74** | 0.26 | 0.47 |
| **Decision Tree** | Ahmad | 0.67 | 0.28 | 0.42 |
| **Logistic Regression** | Zainab | 0.33 | **0.38** | 0.09 |
| **K-Nearest Neighbors** | Harneet | 0.72 | 0.29 | **0.48** |



### PyTorch Deep Learning — Scenario 5 (Cross-App vs. Local 80/20)

| Architecture | Owner | Cross-App F1 | Local 80/20 F1 | Local Subset Acc | Key Strength |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1D-CNN** | Marwa | 0.2642 | **0.6824** | 0.3742 | Peak local F1, 0.86 label acc, sole `SLEEPING` detector |
| **MLP** | Ahmad | **0.3114** | 0.6451 | 0.2929 | Best cross-app DL generalization |
| **ResNet-Tabular** | Zainab | 0.2976 | 0.6612 | **0.4099** | Highest exact 14-label subset accuracy |
| **GRU** | Harneet | 0.2950 | 0.6619 | 0.3041 | Top cross-app precision (`0.6703`) & `WALKING` transfer |

---

## Cryptography & Privacy Benchmarks (Scenarios 6 & 7)

### Scenario 6 — Pre-ML Telemetry Encryption & Differential Privacy
- **Key Exchange:** Diffie-Hellman (1024-bit) + `HKDF-SHA256` derives matching 32-byte session keys between the IoT client (Alice) and ML server (Bob).
- **Zero Disk Leakage:** In-memory RAM decryption (`io.BytesIO`) preserves the exact **`0.9868` Micro F1** baseline (`0%` utility loss).
- **Cipher Speed & Overhead:** **AES-256-GCM** encrypts the `6.3 MB` dataset in **`6.25 ms`** (`31.9×` faster) with **`0%` file bloat** (`6,298 KB`), compared to **Fernet** (`199.4 ms`, `8,397 KB`, `+33.3%` Base64 bloat).
- **Laplace Differential Privacy:** Tightening privacy budget from `ε = 10` to `ε = 1` trades Micro F1 from **`0.9446`** down to **`0.7299`**.

![Scenario 6 Privacy Utility Chart](04_Cryptography/outputs_crypto/Scenario6_Privacy_Utility_Chart.png)



### Scenario 7 — Post-ML Artifact Encryption & Tamper Proofing
- **4 Protected Artifacts:** Local 1D-CNN (`.pt`), Cross-App 1D-CNN (`.pt`), Scenario 5 Results (`.csv`), and Local Random Forest (`3.21 MB` `.pkl`).
- **Performance:** **AES-256-GCM** runs **`13.75×` faster** than Fernet on the Random Forest `.pkl` (`2.8 ms` vs. `38.3 ms` combined encrypt + decrypt) while adding only `+0.03 KB` vs. Fernet's `+33.3%` bloat (`4,284 KB`).
- **Tamper Proofing:** All **`4/4`** artifacts passed bit-for-bit SHA-256 verification in `integrity_manifest.json`, with **`100%` instant rejection** of simulated 1-byte tampering by both SHA-256 and AEAD tags.

![Scenario 7 Artifact Crypto Overhead](04_Cryptography/outputs_crypto/Scenario7_Artifact_Crypto_Overhead.png)

---

## Quick Start

```bash
# 1. Install dependencies
pip install numpy pandas matplotlib scikit-learn torch cryptography

# 2. Run Classical ML benchmarks (Stage 1 & Stage 2)
python 02_ML_Testing/run_team_model_stage1.py
python 02_ML_Testing/run_marwa_stage2_tuned_rf.py

# 3. Run PyTorch Deep Learning (Scenario 5)
python 03_Deep_Learning/run_scenario5_dl.py

# 4. Run Cryptography & Privacy benchmarks (Scenarios 6 & 7)
python 04_Cryptography/run_scenario6_crypto_before.py
python 04_Cryptography/run_scenario7_crypto_after.py
```
