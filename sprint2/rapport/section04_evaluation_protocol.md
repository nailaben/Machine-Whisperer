# Evaluation Protocol and Performance Metrics

**Sprint:** Sprint 2 – Data Understanding and Preprocessing  
**Report Section:** Section 4  
**Author:** Naila (Team Leader)  
**Notebook:** [`evaluation_protocol.ipynb`](evaluation_protocol.ipynb)  

---

## 1. Executive Summary
This protocol defines the standardized, leakage-free experimental framework used by all team members on the **AI4I 2020 Predictive Maintenance Dataset** (`10,000` observations, `339` machine failures, `3.39%` failure prevalence).

- All detectors are trained **exclusively on normal operating cycles** (`Machine failure = 0`).
- Hyperparameter tuning, model comparison, and threshold calibration are carried out **strictly on the Validation partition**.
- The **Test partition** is frozen strictly for final unbiased evaluation after the model and alert threshold are fixed.

---

## 2. Reproducibility & Data Partitioning (`random_state = 42`)

| Partition | File | Total Rows | Normal (`y=0`) | Failures (`y=1`) | Failure Rate | Permitted Usage |
|---|---|---:|---:|---:|---:|---|
| **Training (Normal-Only)** | `X_train.csv` | 6,763 | 6,763 | 0 | 0.00% | Model fitting (`StandardScaler` & `OneHotEncoder` fit on training set only) |
| **Validation** | `X_validation.csv` | 1,500 | 1,449 | 51 | 3.40% | Hyperparameter tuning, model comparison, threshold selection (`results_log.csv`) |
| **Held-Out Test** | `X_test.csv` | 1,500 | 1,449 | 51 | 3.40% | **Final evaluation only** after model and threshold are frozen |

![Data Partition and Failure Modes](../figures/evaluation_split_distribution.png)
*Figure 1: Leakage-free 70 / 15 / 15 partition distribution (`6,763` normal-only training rows, `1,500` validation rows, `1,500` held-out test rows) and physical failure-mode counts inside the validation benchmark (`51` failures).*

### Leakage Prevention Rules
- **Dropped Identifiers:** `UDI`, `Product ID`.
- **Dropped Failure-Cause Indicators:** `TWF`, `HDF`, `PWF`, `OSF`, `RNF` are excluded from the 10 input features and kept in `metadata_*.csv` exclusively for error analysis.
- **Approved Feature Matrix (10 features):** `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Temperature difference [K]`, `Power proxy`, `Type_L`, `Type_M`, `Type_H`.

---

## 3. Evaluation Metrics

| Metric | Definition | Role in Machine Whisperer |
|---|---|---|
| **Recall (Failure)** | $TP / (TP + FN)$ | Primary safety metric: share of real breakdowns detected |
| **Precision** | $TP / (TP + FP)$ | Share of triggered alerts that are genuine breakdowns |
| **False-Alarm Rate (FAR / FPR)** | $FP / (FP + TN)$ | Operational alert-fatigue indicator (target `< 10%`) |
| **Specificity** | $TN / (TN + FP)$ | Normal cycle retention rate |
| **F1 (Failure) & Macro F1** | Harmonic mean of Precision & Recall | Imbalance-aware classification balance |
| **ROC-AUC** | Area under TPR vs. FPR curve | Threshold-free global ranking separability |
| **PR-AUC (Average Precision)** | Area under Precision vs. Recall curve | **Primary threshold-free benchmark** under 3.4% prevalence |
| **Confusion Matrix** | $TP, FP, FN, TN$ | Concrete inspection vs. missed-failure breakdown |

---

## 4. Baseline Verification (Isolation Forest on Validation Split)

| Metric | Validation Baseline Value | Notes |
|---|---:|---|
| **Recall (Failure)** | **72.55%** | Detected **37** of **51** validation failures (`FN=14`) |
| **Precision** | **7.30%** | `37` true alarms out of `507` alerts |
| **False-Alarm Rate (FAR)** | **32.44%** | `470` false alarms out of `1449` normal cycles |
| **Specificity** | **67.56%** | `TN=979` |
| **F1 (Failure)** | **0.1326** | Macro F1 = `0.4672` |
| **ROC-AUC** | **0.7860** | Strong initial normal/anomaly ranking |
| **PR-AUC** | **0.1016** | ~3.0x random baseline (`0.0340`) |
| **Accuracy (Informational)** | 67.73% | Not used for model selection due to 96.6% normal majority |

![Validation Baseline Overview](../figures/evaluation_protocol_overview.png)
*Figure 2: Baseline Isolation Forest validation confusion matrix (`TP=37, FP=470`), Precision-Recall curve (`PR-AUC=0.1016`), and per-mode failure recall (`PWF=100.0%`, `OSF=83.3%`, `HDF=70.8%`, `TWF=40.0%`, `RNF=50.0%`). The high `FAR=32.44%` demonstrates why Sprint 3 tuning and Sprint 4 threshold calibration are essential.*
