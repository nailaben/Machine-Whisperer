# Model Card — Machine Whisperer

## 1. Model Overview

| Field | Description |
|---|---|
| Project | Machine Whisperer |
| Task | Semi-supervised machine anomaly detection |
| Dataset | AI4I 2020 Predictive Maintenance |
| Model | One-Class Support Vector Machine (OCSVM) |
| Kernel | RBF |
| Status | Provisional deployment candidate |
| Framework | Scikit-learn |

The model identifies potentially anomalous machine operating conditions from sensor measurements. It is trained using normal observations only.

**Important:** OCSVM is the provisional candidate documented by the model-selection stage. Final model selection remains subject to the team's final validation and handover.

## 2. Intended Use

The model is intended to:

- Detect unusual machine operating conditions.
- Generate anomaly scores for incoming machine observations.
- Classify observations using a frozen decision threshold.
- Support predictive-maintenance analysis.

The model is a decision-support component. Its output should not be treated as a confirmed diagnosis of machine failure.

## 3. Dataset and Training Protocol

Dataset: AI4I 2020 Predictive Maintenance Dataset.

| Split | Observations | Purpose |
|---|---:|---|
| Training | 6,763 | Normal observations only |
| Validation | 1,500 | Model selection and threshold analysis |
| Test | 1,500 | Final held-out evaluation |

The validation and test sets each contain 1,449 normal observations and 51 failure observations.

The test set was kept separate from model selection and threshold tuning. The classification threshold was selected using validation data only.

## 4. Input Features

The model expects exactly 10 features in the following order:

1. Air temperature [K]
2. Process temperature [K]
3. Rotational speed [rpm]
4. Torque [Nm]
5. Tool wear [min]
6. Temperature difference [K]
7. Power proxy
8. Type_L
9. Type_M
10. Type_H

Two engineered features are added:

- Temperature difference = Process temperature − Air temperature
- Power proxy = Torque × Rotational speed

The categorical feature `Type` is encoded using one-hot encoding with the categories L, M and H.

## 5. Preprocessing

The deployment pipeline reuses the fitted preprocessing artifacts
originally prepared during Sprint 2 and stored in `sprint3/models/`:

- `sprint3/models/scaler.joblib`: standardizes the seven numerical features.
- `sprint3/models/type_encoder.joblib`: transforms the categorical feature `Type`.

The scaler and encoder are not refitted during inference.

The preprocessing implementation is located in `preprocessing.py`.

A comparison against the original Sprint 2 validation matrix confirmed numerical equivalence:

- 1,500 observations compared.
- 10 features compared.
- Maximum absolute difference: approximately 8.88 × 10⁻¹⁶.

## 6. Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | One-Class SVM |
| Kernel | RBF |
| nu | 0.001 |
| gamma | 0.01 |
| Number of input features | 10 |
| Number of support vectors | 11 |

Model artifact: `sprint3/models/ocsvm_best.joblib`

## 7. Anomaly Score and Decision Threshold

The anomaly score is calculated as:

`anomaly_score = -decision_function(X)`

A higher score indicates a more anomalous observation.

The frozen classification threshold is:

| Parameter | Value |
|---|---:|
| Threshold | -0.2489298107524287 |
| FAR constraint | 5% |
| Selected on | Validation set |
| Validation recall | 64.71% |
| Validation precision | 32.35% |
| Validation FAR | 4.76% |

The threshold was selected by evaluating candidate thresholds on the validation set and choosing the highest-recall threshold satisfying the FAR constraint of 5%.

The binary decision rule is:

- `is_anomaly = 1` if `anomaly_score >= threshold`.
- `is_anomaly = 0` otherwise.

The threshold is loaded from `sprint4/frozen_threshold.json`. It is not recalculated during inference.

## 8. Validation and Test Performance

### 8.1 Provisional Model-Selection Benchmark

The provisional model-selection report records:

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9275 |
| PR-AUC | 0.4013 |
| Best validation F1 | 0.4737 |
| Recall at FAR ≤ 5% | 64.71% |
| Recall at FAR ≤ 10% | 76.47% |
| Indicative CPU latency | 0.123 ms |

These values come from the model-selection benchmark and represent its provisional evaluation.

The latency is an indicative benchmark result, not a production service-level guarantee.

### 8.2 Final Held-Out Test Evaluation

After freezing the threshold on validation, the same threshold was applied to the held-out test set.

| Metric | Value |
|---|---:|
| Precision | 0.3118 |
| Recall | 0.5686 |
| F1-score | 0.4028 |
| FAR | 0.0442 |
| ROC-AUC | 0.9384 |
| PR-AUC | 0.4567 |

Confusion matrix:

| | Predicted anomaly | Predicted normal |
|---|---:|---:|
| Actual failure | TP = 29 | FN = 22 |
| Actual normal | FP = 64 | TN = 1,385 |

The test FAR is approximately 4.42%, which remains below the 5% constraint.

The test recall is lower than the validation recall. This difference reflects the model's performance on unseen observations and was not used to modify the frozen threshold.

## 9. Deployment Verification

The deployment pipeline consists of:

1. Raw machine observations.
2. Feature engineering.
3. Numerical scaling and categorical encoding.
4. OCSVM inference.
5. Anomaly score generation.
6. Binary anomaly classification using the frozen threshold.

The implementation is available in:

- `preprocessing.py`
- `final_model.py`

The deployment exposes two functions:

- `predict_anomaly_scores()`: generates anomaly scores.
- `predict_anomalies()`: generates anomaly scores and binary predictions.

Verification results:

- Preprocessing matches the original validation matrix within a tolerance of 1e-6.
- Deployment scores match the saved Sprint 3 validation scores within a tolerance of 1e-6.
- 1,500 validation observations were compared.
- Maximum score difference: approximately 1.78 × 10⁻¹⁵.
- All validation anomaly decisions were reproduced.
- 33 true positives and 69 false positives were obtained, matching the frozen-threshold validation results.
- The threshold was successfully loaded from the frozen threshold artifact.

## 10. Limitations and Risks

- The model is trained only on normal observations.
- An anomaly score does not prove that a machine failure has occurred.
- Performance may change when the model encounters operating conditions not represented in the training dataset.
- The model may generate false alarms and miss actual failures.
- The test recall is 56.86%, meaning some failures remain undetected.
- The provisional model choice must still be confirmed by the team.
- The model should be monitored and periodically reassessed when new operating data becomes available.

## 11. Handover Status

The following deployment tasks have been completed locally:

- Reproduced the original Sprint 2 preprocessing.
- Loaded the trained OCSVM model.
- Retrieved and integrated the frozen validation threshold.
- Implemented score generation and binary anomaly prediction.
- Verified deployment scores against the original validation scores.
- Documented the held-out test results.

The remaining handover item is confirmation of the final model selection by the team and integration into the final application.

## 12. Artifact Inventory

| Artifact | Purpose |
|---|---|
| `preprocessing.py` | Reproduces training preprocessing |
| `final_model.py` | Loads OCSVM, generates scores and applies the frozen threshold |
| `model_card.md` | Documents model behavior, performance and limitations |
| `sprint3/models/scaler.joblib` | Fitted numerical scaler |
| `sprint3/models/type_encoder.joblib` | Fitted categorical encoder |
| `ocsvm_best.joblib` | Trained OCSVM model |
| `frozen_threshold.json` | Frozen threshold selected on validation |
| `test_results.json` | Held-out test evaluation results |

---

**Document status:** Provisional deployment candidate — threshold integration and local verification completed; awaiting final team model-selection confirmation.