"""Experimental failure-mode classifier, kept separate from the deployed OCSVM.

Run from the project root with:
    python sprint4/deployment/failure_cause_model.py

The script trains one binary model per AI4I failure flag, selects a conservative
decision threshold on validation data, and reports held-out test performance.
Failure flags are targets only and are never used as input features.
"""

from pathlib import Path
from functools import lru_cache

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "ai4i2020.csv"
PROCESSED_DIR = PROJECT_ROOT / "sprint2" / "processed"

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
INPUT_FEATURES = ["Type", *NUMERIC_FEATURES]
FAILURE_MODES = {
    "TWF": "Tool wear failure",
    "HDF": "Heat dissipation failure",
    "PWF": "Power failure",
    "OSF": "Overstrain failure",
    "RNF": "Random failure",
}
MIN_VALIDATION_PREDICTIONS = 3
TARGET_VALIDATION_PRECISION = 0.80
# The AI4I telemetry supports estimates for the four rule-driven modes.
# RNF is random by definition and is therefore not predictable from these inputs.
SUPPORTED_CAUSE_FLAGS = ("TWF", "HDF", "PWF", "OSF")


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Recreate the documented split and verify held-out IDs against metadata."""
    raw = pd.read_csv(DATA_PATH)
    target = "Machine failure"
    train_pool, remainder = train_test_split(
        raw,
        train_size=0.70,
        stratify=raw[target],
        random_state=42,
    )
    validation, test = train_test_split(
        remainder,
        test_size=0.50,
        stratify=remainder[target],
        random_state=42,
    )

    for name, split in (("validation", validation), ("test", test)):
        frozen_ids = set(
            pd.read_csv(PROCESSED_DIR / f"metadata_{name}.csv")["UDI"]
        )
        if set(split["UDI"]) != frozen_ids:
            raise ValueError(
                f"Recreated {name} IDs do not match the project's frozen split."
            )
    return train_pool, validation, test


def make_model() -> object:
    prep = ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
        ]
    )
    forest = RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    return make_pipeline(prep, forest)


def make_calibrated_cause_model() -> object:
    """Calibrate each cause score with sigmoid calibration on training folds."""
    return CalibratedClassifierCV(
        estimator=make_model(),
        method="sigmoid",
        cv=3,
    )


def choose_threshold(y_true: pd.Series, probabilities) -> float | None:
    """Choose a validation threshold only when there is minimally useful support."""
    candidates = sorted(set(float(p) for p in probabilities), reverse=True)
    best = None
    for threshold in candidates:
        predicted = probabilities >= threshold
        if int(predicted.sum()) < MIN_VALIDATION_PREDICTIONS:
            continue
        precision = precision_score(y_true, predicted, zero_division=0)
        if precision < TARGET_VALIDATION_PRECISION:
            continue
        recall = recall_score(y_true, predicted, zero_division=0)
        f1 = f1_score(y_true, predicted, zero_division=0)
        candidate = (recall, f1, precision, threshold)
        if best is None or candidate > best:
            best = candidate
    return None if best is None else best[3]


def positive_probability(model, features) -> pd.Series:
    """Return P(failure=1), including splits where training saw one class only."""
    classes = list(model.classes_)
    if 1 not in classes:
        return pd.Series(0.0, index=features.index)
    return pd.Series(
        model.predict_proba(features)[:, classes.index(1)],
        index=features.index,
    )


@lru_cache(maxsize=1)
def load_supported_cause_models() -> tuple[dict, dict]:
    """Train rule-driven cause models once and keep validation thresholds."""
    train, validation, _ = load_splits()
    models = {}
    thresholds = {}

    for flag in SUPPORTED_CAUSE_FLAGS:
        model = make_calibrated_cause_model()
        model.fit(train[INPUT_FEATURES], train[flag].astype(int))
        validation_prob = positive_probability(model, validation[INPUT_FEATURES])
        threshold = choose_threshold(validation[flag].astype(int), validation_prob)
        models[flag] = model
        thresholds[flag] = threshold

    return models, thresholds


def predict_possible_failure_causes(readings: pd.DataFrame) -> pd.DataFrame:
    """Estimate telemetry-supported failure patterns, not a confirmed diagnosis.

    Required columns: Type and the five numeric sensor features. For each row,
    returns model scores, threshold decisions, and a list of possible causes.
    Returned likelihoods are sigmoid-calibrated model estimates, not diagnostic
    certainty. Reliability is limited by the small number of labeled failures;
    RNF is excluded because it is random and independent of sensor readings.
    """
    missing = [column for column in INPUT_FEATURES if column not in readings]
    if missing:
        raise ValueError(f"Missing sensor columns: {missing}")

    models, thresholds = load_supported_cause_models()
    result = pd.DataFrame(index=readings.index)
    for flag in SUPPORTED_CAUSE_FLAGS:
        score = positive_probability(models[flag], readings[INPUT_FEATURES])
        result[f"{flag}_score"] = score
        threshold = thresholds[flag]
        result[f"{flag}_possible"] = (
            score >= threshold if threshold is not None else False
        )
        result[f"{flag}_threshold_supported"] = threshold is not None

    result["possible_causes"] = [
        [
            {
                "code": flag,
                "name": FAILURE_MODES[flag],
                "likelihood": float(result.iloc[i][f"{flag}_score"]),
            }
            for flag in SUPPORTED_CAUSE_FLAGS
        ]
        for i in range(len(result))
    ]
    return result


def evaluate() -> None:
    train, validation, test = load_splits()

    print("Experimental failure-cause classification (not a diagnosis)")
    print("Independent test split is used only for final reporting.\n")

    for flag, name in FAILURE_MODES.items():
        model = (
            make_calibrated_cause_model()
            if flag in SUPPORTED_CAUSE_FLAGS
            else make_model()
        )
        model.fit(train[INPUT_FEATURES], train[flag].astype(int))

        validation_y = validation[flag].astype(int)
        validation_prob = positive_probability(model, validation[INPUT_FEATURES])
        threshold = choose_threshold(validation_y, validation_prob)
        positives_train = int(train[flag].sum())
        positives_val = int(validation_y.sum())
        positives_test = int(test[flag].sum())

        if threshold is None:
            print(
                f"{flag} | {name}: INSUFFICIENT VALIDATION EVIDENCE "
                f"(train={positives_train}, validation={positives_val}, "
                f"test={positives_test}); no cause prediction enabled."
            )
            continue

        test_y = test[flag].astype(int)
        test_prob = positive_probability(model, test[INPUT_FEATURES])
        test_pred = test_prob >= threshold
        support = int(test_pred.sum())
        precision = precision_score(test_y, test_pred, zero_division=0)
        recall = recall_score(test_y, test_pred, zero_division=0)
        f1 = f1_score(test_y, test_pred, zero_division=0)
        brier = brier_score_loss(test_y, test_prob)
        print(
            f"{flag} | {name}: train positives={positives_train}, "
            f"validation positives={positives_val}, test positives={positives_test}; "
            f"threshold={threshold:.3f}, test predictions={support}, "
            f"precision={precision:.3f}, recall={recall:.3f}, F1={f1:.3f}, "
            f"calibrated Brier score={brier:.4f}"
        )


if __name__ == "__main__":
    evaluate()
