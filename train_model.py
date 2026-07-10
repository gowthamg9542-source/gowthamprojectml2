import os
import pickle
import shutil
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)
DATASET_CANDIDATES = [
    DATASET_DIR / "gym_exercise_data.csv",
    BASE_DIR / "gym_exercise_data.csv",
    BASE_DIR.parent / "megaGymDataset.csv",
]


def find_dataset_path():
    for path in DATASET_CANDIDATES:
        if path.exists():
            if path != DATASET_DIR / "gym_exercise_data.csv":
                target_path = DATASET_DIR / "gym_exercise_data.csv"
                shutil.copyfile(path, target_path)
                return target_path
            return path
    raise FileNotFoundError("Could not find a dataset file in the project folder or workspace root.")


def build_model():
    dataset_path = find_dataset_path()
    df = pd.read_csv(dataset_path)

    required_columns = ["Type", "Equipment", "Level", "Rating", "BodyPart"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df[required_columns].copy()
    df["Type"] = df["Type"].fillna("Unknown").astype(str)
    df["Equipment"] = df["Equipment"].fillna("Unknown").astype(str)
    df["Level"] = df["Level"].fillna("Unknown").astype(str)
    df["BodyPart"] = df["BodyPart"].fillna("Unknown").astype(str)
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce").fillna(0.0)

    X = pd.get_dummies(df[["Type", "Equipment", "Level", "Rating"]], columns=["Type", "Equipment", "Level"])
    y = df["BodyPart"]

    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled["Rating"] = scaler.fit_transform(X[["Rating"]])

    label_encoder = LabelEncoder()
    label_encoder.fit(y)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_scaled, y)

    feature_columns = list(X_scaled.columns)

    with open(BASE_DIR / "fitness_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(BASE_DIR / "scaler.pkl", "wb") as f:
        pickle.dump({"scaler": scaler, "feature_columns": feature_columns}, f)
    with open(BASE_DIR / "label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    return dataset_path


if __name__ == "__main__":
    dataset_path = build_model()
    print(f"Training complete. Dataset used: {dataset_path}")
