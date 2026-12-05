import glob
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_GZ_FOLDER = os.path.join(BASE_DIR, "public_data", "ExtraSensory.per_uuid_features_labels")
OUTPUT_CSV = os.path.join(BASE_DIR, "public_data", "extrasensory_14labels_clean.csv")

file_paths = sorted(glob.glob(os.path.join(RAW_GZ_FOLDER, "*.features_labels.csv.gz")))
assert len(file_paths) > 0, f"No .features_labels.csv.gz files found in: {RAW_GZ_FOLDER}"
print(f"Found {len(file_paths)} compressed participant files.")

rename_map = {
    "label:FIX_walking": "label:WALKING",
    "label:FIX_running": "label:RUNNING",
    "label:LOC_home": "label:AT_HOME",
}

target_raw_labels = [
    "label:SITTING",
    "label:FIX_walking",
    "label:FIX_running",
    "label:SLEEPING",
    "label:LOC_home",
    "label:AT_SCHOOL",
    "label:IN_A_CAR",
    "label:IN_CLASS",
    "label:COMPUTER_WORK",
    "label:SURFING_THE_INTERNET",
    "label:PHONE_IN_POCKET",
    "label:PHONE_IN_HAND",
    "label:PHONE_IN_BAG",
    "label:PHONE_ON_TABLE",
]

sample_cols = pd.read_csv(file_paths[0], compression="gzip", nrows=1).columns
feature_cols = [c for c in sample_cols if c.startswith(("raw_acc:", "proc_gyro:"))]
keep_cols = ["timestamp"] + feature_cols + target_raw_labels

chunks = []
for path in file_paths:
    uuid = os.path.basename(path).split(".")[0]
    df = pd.read_csv(path, compression="gzip", usecols=lambda c: c in keep_cols)
    df = df.rename(columns=rename_map)

    # Keep rows with valid sensor readings and at least one of the 14 labels active
    final_labels = [rename_map.get(c, c) for c in target_raw_labels]
    df[final_labels] = df[final_labels].fillna(0)
    df = df.dropna(subset=feature_cols)
    df = df[df[final_labels].sum(axis=1) > 0].copy()

    df.insert(0, "uuid", uuid)
    chunks.append(df)

clean_df = pd.concat(chunks, ignore_index=True)
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
clean_df.to_csv(OUTPUT_CSV, index=False)

print(f"\nSaved 14-label public dataset to: {OUTPUT_CSV}")
print(f"Final shape: {clean_df.shape} | Unique participants: {clean_df['uuid'].nunique()}")
print("\nActive counts per label:")
final_labels = [rename_map.get(c, c) for c in target_raw_labels]
print((clean_df[final_labels] > 0).sum().sort_values(ascending=False))