
import json
from pathlib import Path

import joblib
import pandas as pd

from sprint4.deployment.preprocessing import (
    FEATURE_ORDER,
    preprocess_data,
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT / "sprint3" / "models" / "ocsvm_best.joblib"
)

THRESHOLD_PATH = (
    PROJECT_ROOT / "sprint4" / "frozen_threshold.json"
)


# Load trained OCSVM model
model = joblib.load(MODEL_PATH)

# Load the officially frozen threshold
with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
    threshold_config = json.load(file)

THRESHOLD = threshold_config["threshold"]


# Check model compatibility
if model.n_features_in_ != len(FEATURE_ORDER):
    raise ValueError(
        f"Model expects {model.n_features_in_} features, "
        f"but preprocessing produces {len(FEATURE_ORDER)}."
    )

# Check threshold provenance
if threshold_config["chosen_on"] != "validation":
    raise ValueError("Threshold must be selected on validation data.")

if threshold_config["model"] != "ocsvm":
    raise ValueError("Threshold does not belong to the OCSVM model.")


def predict_anomaly_scores(data: pd.DataFrame) -> pd.DataFrame:
    """
    Generate anomaly scores from raw machine data.
    Higher scores indicate more anomalous observations.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if "UDI" in data.columns:
        identifiers = data["UDI"].reset_index(drop=True)
    else:
        identifiers = pd.Series(range(len(data)), name="UDI")

    X = preprocess_data(data)

    scores = -model.decision_function(X.to_numpy())

    return pd.DataFrame({
        "UDI": identifiers,
        "anomaly_score": scores,
    })


def predict_anomalies(data: pd.DataFrame) -> pd.DataFrame:
    """
    Predict anomaly scores and binary anomaly labels
    using the officially frozen validation threshold.
    """

    results = predict_anomaly_scores(data)

    results["is_anomaly"] = (
        results["anomaly_score"] >= THRESHOLD
    ).astype(int)

    return results
