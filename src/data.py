"""Read immutable local snapshots and make target-independent row/group IDs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

CAR_NUMERIC = ["Mileage(miles)", "Registration_Year", "Previous Owners", "Doors", "Seats"]
CAR_CATEGORICAL = ["title", "Fuel type", "Body type", "Engine", "Gearbox", "Emission Class", "Service history"]
CAR_FEATURES = CAR_NUMERIC + CAR_CATEGORICAL
PIMA_FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_snapshot(root: Path, name: str) -> pd.DataFrame:
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    entry = manifest[name]
    path = root / entry["path"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {entry['path']}. See data/README.md to supply the original snapshot.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {entry['path']}: refusing to silently benchmark different data")
    frame = pd.read_csv(path)
    if list(frame.shape) != entry["shape"]:
        raise ValueError(f"Unexpected shape for {name}: {frame.shape}")
    return frame


def predictor_groups(frame: pd.DataFrame) -> pd.Series:
    """SHA-256 of canonical predictor values only; never use the price."""
    def fingerprint(row):
        values = [None if pd.isna(v) else v.item() if isinstance(v, np.generic) else v for v in row]
        return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return frame.apply(lambda row: fingerprint(row.tolist()), axis=1).rename("group_id")


def prepare_cars(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    values = raw.drop(columns=["Unnamed: 0"])
    keep = ~values.duplicated(keep="first")
    clean = values.loc[keep].reset_index(drop=True)
    x = clean[CAR_FEATURES].copy()
    y = clean["Price"].astype(float)
    meta = pd.DataFrame({"row_id": [f"car_{i:05d}" for i in np.flatnonzero(keep)],
                         "group_id": predictor_groups(x)})
    return x, y, meta


def load_cars(root: Path) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    return prepare_cars(load_snapshot(root, "cars"))


def load_pima(root: Path) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    data = load_snapshot(root, "pima")
    x, y = data[PIMA_FEATURES].copy(), data["Outcome"].astype(int)
    meta = pd.DataFrame({"row_id": [f"pima_{i:04d}" for i in range(len(data))]})
    return x, y, meta


def load_food(root: Path) -> pd.DataFrame:
    return load_snapshot(root, "food")
