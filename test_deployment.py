import json
from pathlib import Path

import numpy as np
import pandas as pd

from sprint4.deployment.final_model import predict_anomalies

PROJECT_ROOT = Path(__file__).resolve().parent

raw = pd.read_csv(PROJECT_ROOT / "ai4i2020.csv").set_index("UDI")

with open(
    PROJECT_ROOT / "sprint4" / "frozen_threshold.json",
    "r",
    encoding="utf-8",
) as file:
    threshold = json.load(file)["threshold"]


for split in ["validation", "test"]:

    meta = pd.read_csv(
        PROJECT_ROOT / f"sprint2/processed/metadata_{split}.csv"
    )

    expected = pd.read_csv(
        PROJECT_ROOT / f"sprint3/scores/ocsvm_scores_{split}.csv"
    )

    data = raw.loc[meta["UDI"]].reset_index()

    result = predict_anomalies(data)

    expected_scores = expected["anomaly_score"].to_numpy()
    actual_scores = result["anomaly_score"].to_numpy()

    expected_predictions = (expected_scores >= threshold).astype(int)
    actual_predictions = result["is_anomaly"].to_numpy()

    max_difference = np.abs(actual_scores - expected_scores).max()

    assert len(result) == len(expected), "Row count mismatch"

    assert np.allclose(
        actual_scores,
        expected_scores,
        atol=1e-10,
    ), "Anomaly scores do not match"

    assert np.array_equal(
        actual_predictions,
        expected_predictions,
    ), "Predictions do not match"

    print(f"\n{split.upper()}")
    print("Rows:", len(result))
    print("Scores identical: True")
    print("Max difference:", max_difference)
    print("Predictions identical: True")
    print("Predicted anomalies:", actual_predictions.sum())

print("\nAll deployment tests passed!")