# Project Definition – Machine Whisperer

**Owner:** Naila (Team Leader)  
**Sprint:** Sprint 1 – Topic, Datasets and Research  
**Updated:** 1 December 2026 (aligned with final deadline: **8 December 2026**)

---

## 1. Project Goal
**Machine Whisperer** is a semi-supervised predictive maintenance system that learns the normal operating profile of an industrial machine from sensor telemetry and flags anomalous operating states (`Inspect` vs. `Normal`) before catastrophic machine breakdown occurs.

In addition to delivering an overall anomaly score and decision, the application provides **per-sample parameter attribution**—highlighting which input sensors deviate most strongly from normal machine behavior—so maintenance technicians can prioritize diagnostics quickly.

---

## 2. Approach & Methodology
- **Semi-Supervised & Self-Supervised Anomaly Detection:** Failure events are rare (~3.39% in AI4I 2020). Rather than relying on supervised binary classifiers that risk memorizing specific failure rules, models are trained **strictly on normal operating rows (`Machine failure = 0`)**:
  - **Isolation Forest** (Naila)
  - **One-Class SVM** (Iman)
  - **Autoencoder** (Liliana — self-supervised reconstruction error)
  - **Local Outlier Factor** (Fatima — `novelty=True`)
- **Strict Leakage-Free Partitioning (Section 8.1):**
  - **Training set (`X_train`):** 6,763 normal-only rows (`y = 0`).
  - **Validation set (`X_validation`):** 1,500 stratified rows (1,449 normal + 51 failures) used for hyperparameter tuning, model comparison, and alert-threshold selection.
  - **Test set (`X_test`):** 1,500 stratified held-out rows (1,449 normal + 51 failures) frozen strictly for final unbiased evaluation and per-failure-mode error analysis.
- **No Target Leakage:** Identifiers (`UDI`, `Product ID`) and failure-mode indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded from model inputs and used solely for error analysis.

---

## 3. Dataset & Known Scope
- **Dataset:** AI4I 2020 Predictive Maintenance Dataset (Matzka, 2020; UCI ID 601; 10,000 observations, 0 missing values, 339 failures = 3.39%).
- **Input Features (after Sprint 2 Feature Study & Preprocessing):**
  - Scaled numeric sensors: `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`.
  - Engineered physical quantities (approved via `sprint2/feature_recommendation.json`): `Temperature difference [K]` and `Power proxy` (`Torque × Rotational speed`).
  - One-hot encoded categorical type: `Type_L`, `Type_M`, `Type_H`.
- **Dataset Limitation (Required Disclosure):** AI4I 2020 contains **one independent row per observation**, not continuous vibration time-series waveforms; furthermore, `RNF` failures occur at random (~0.1%) independent of sensor parameters.

---

## 4. Success Criteria & Evaluation Metrics
Because failure prevalence is only ~3.4%, standard accuracy is misleading. Detectors are evaluated using:
1. **Recall on Failures (Safety / Downtime Prevention)** — primary operational priority.
2. **False-Alarm Rate (FAR / FPR) & Precision** — keeping false alerts manageable (< 10% target) to avoid technician alert fatigue.
3. **PR-AUC (Average Precision)** — primary threshold-independent metric for extreme class imbalance, complemented by **ROC-AUC**, **F1 (Failure)**, **Macro F1**, and the **Confusion Matrix**.
4. **Deployment Readiness:** Real-time CPU inference (< 20 ms/sample target) and Section 8.2 per-feature deviation explainability inside the Streamlit application.

---

## 5. Team Roles, Reviewers & Compressed Schedule (Final Deadline: 8 Dec 2026)

| Member | Role | Core Ownership | Peer Reviewer For |
|---|---|---|---|
| **Naila** | Team Leader | Planning, evaluation protocol, Isolation Forest, model selection criteria, conclusion & limits, Moodle submission | Autoencoder (Liliana) |
| **Iman** | Data Lead | Dataset audit, EDA, One-Class SVM, error analysis, notebook reproducibility | Local Outlier Factor (Fatima) |
| **Liliana** | Modeling Lead | Preprocessing pipeline, Autoencoder, final model & scaler export, model card | — |
| **Wissal** | Deployment Lead | Streamlit UI, `predict.py`, `explain.py`, model integration, deployment & demo | One-Class SVM (Iman) |
| **Fatima** | Research Lead | Engineered-feature study, Local Outlier Factor, comparison charts, threshold study, final report PDF & master PPTX | Isolation Forest (Naila) |

### Compressed Sprint Roadmap
- **Sprint 1 (9 – 15 Nov):** Project definition, dataset audit, algorithm plan, references, report outline.
- **Sprint 2 (16 – 22 Nov):** EDA, feature study, preprocessing & normal-only split, evaluation protocol, UI prototype.
- **Sprint 3 (23 Nov – 3 Dec):** Train & log all 4 detectors, peer reviews, `predict.py` & `explain.py`, theory sections.
- **Sprint 4 (4 – 6 Dec):** Model selection meeting (4 Dec), final model & scaler export (4 Dec), threshold selection & test evaluation (5 Dec), error analysis & app deployment (6 Dec).
- **Sprint 5 (7 – 8 Dec):** Clean notebooks, final report PDF & PPTX assembly (7–8 Dec morning), rehearsal & Moodle submission (**8 Dec**).


---

## 6. Protocol Visualization

![Data Split Distribution](../sprint2/figures/evaluation_split_distribution.png)
*Leakage-free 70 / 15 / 15 split (`6,763` normal train, `1,500` validation, `1,500` held-out test) and validation failure-mode distribution.*
