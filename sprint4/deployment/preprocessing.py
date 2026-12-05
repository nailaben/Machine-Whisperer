
from pathlib import Path

import joblib
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "sprint3" / "models"

scaler = joblib.load(MODELS_DIR / "scaler.joblib")
encoder = joblib.load(MODELS_DIR / "type_encoder.joblib")

# Exact feature order used during OCSVM training
NUMERICAL_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature difference [K]",
    "Power proxy",
]

CATEGORICAL_FEATURES = ["Type"]

FEATURE_ORDER = NUMERICAL_FEATURES + [
    "Type_L",
    "Type_M",
    "Type_H",
]


def preprocess_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw predictive-maintenance data into
    the exact 10-feature representation expected by OCSVM.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    required_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Type",
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = data.copy()

    # 1. Feature engineering
    df["Temperature difference [K]"] = (
        df["Process temperature [K]"]
        - df["Air temperature [K]"]
    )

    df["Power proxy"] = (
        df["Torque [Nm]"]
        * df["Rotational speed [rpm]"]
    )

    # 2. Scale numerical features
    numerical_scaled = pd.DataFrame(
        scaler.transform(df[NUMERICAL_FEATURES]),
        columns=NUMERICAL_FEATURES,
        index=df.index,
    )

    # 3. One-hot encode categorical feature
    encoded_array = encoder.transform(df[CATEGORICAL_FEATURES])

    encoded_df = pd.DataFrame(
        encoded_array,
        columns=encoder.get_feature_names_out(CATEGORICAL_FEATURES),
        index=df.index,
    )

    # 4. Combine features in the exact training order
    X = pd.concat(
        [numerical_scaled, encoded_df],
        axis=1,
    )

    X = X[FEATURE_ORDER]

    if X.isnull().any().any():
        raise ValueError("Preprocessed data contains missing values.")

    return X
