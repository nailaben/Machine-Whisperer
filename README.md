# Machine Whisperer – Predictive Maintenance via Anomaly Detection

**Machine Whisperer** is a semi-supervised machine learning application built on the **AI4I 2020 Predictive Maintenance Dataset** (`10,000` observations, `3.39%` failure rate). Models learn normal machine operating behavior exclusively from healthy records (`Machine failure = 0`), flag abnormal readings (`Normal` vs. `Inspect`), and highlight the sensor parameters deviating most from normal operation.

---

## Repository Structure

```text
Machine-Whisperer/
├── ai4i2020.csv                                  # Raw UCI AI4I 2020 dataset
├── Task_Assignment_Machine_Whisperer_Updated_v7.docx
├── Scores/                                       # Combined 4-model anomaly score tables (`Validation.csv`, `test.csv`)
├── sprint1/                                      # Project definition, dataset audit, algorithm plan, app spec, references, outline
│   ├── project_definition.md
│   ├── dataset_audit.md / dataset_audit_summary.json
│   ├── algorithm_plan.pdf
│   ├── app_spec.md
│   ├── references.md
│   └── report-outline.md
├── sprint2/                                      # EDA, feature check, preprocessing, evaluation protocol, report sections
│   ├── eda1.ipynb / feature_dictionary.csv
│   ├── feature_check.ipynb / feature_recommendation.json
│   ├── preprocessing.ipynb / processed/          # Frozen 70/15/15 splits (train normal-only=6763, val=1500, test=1500)
│   ├── evaluation_protocol.ipynb / .md / .docx / _results.json
│   └── rapport/                                  # Compiled Sections 01–05 (.md & .docx) ready for final assembly
├── sprint3/                                      # Detector training, tuning logs, scores, theory, peer reviews
│   ├── train_isolation_forest.ipynb              # Naila
│   ├── train_ocsvm.ipynb                         # Iman
│   ├── train_gmm.ipynb                           # Iman (Gaussian Mixture)
│   ├── train_autoencoder.ipynb                   # Liliana
│   ├── results_log.csv                           # Shared validation experiment log (206 runs)
│   ├── scores/                                   # Per-detector & combined (`Validation.csv`, `test.csv`) anomaly scores
│   ├── models/                                   # Saved model checkpoints
│   └── figures/                                  # Diagnostic plots
├── sprint4/                                      # Model selection framework, threshold study, error analysis
│   ├── model_selection_benchmark.ipynb
│   ├── model_selection.md
│   └── model_selection_criteria.docx
├── sprint5/                                      # Final checklist, conclusion & limits (Sec 16), presentation slides
│   ├── final_checklist_8_points.md
│   ├── section16_conclusion_and_limits.md / .docx
│   └── naila_evaluation_selection_slides.pptx
└── interface_integrated/                         # Streamlit web application
    └── interface_code/app.py
```

---

## Protocol & Data Split Summary

| Split | Rows | Normal (`y=0`) | Failure (`y=1`) | Purpose |
|---|---:|---:|---:|---|
| **Train** (`X_train.csv`) | 6,763 | 6,763 | 0 | Normal-only detector fitting (`random_state=42`) |
| **Validation** (`X_validation.csv`) | 1,500 | 1,449 | 51 | Hyperparameter tuning, model comparison, threshold calibration |
| **Test** (`X_test.csv`) | 1,500 | 1,449 | 51 | Held-out unbiased final evaluation & failure-mode error analysis |

- **Leakage Rules:** `UDI`, `Product ID`, and failure-cause flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are never used as features.
- **Engineered Features (Approved):** `Temperature difference [K]` and `Power proxy` (`Torque × Rotational speed`).

---

## Team & Responsibilities (Final Deadline: 8 Dec 2026)

- **Naila (Team Leader):** Project definition, evaluation protocol, Isolation Forest, Autoencoder review, model selection criteria, conclusion & limits, slides, Moodle submission.
- **Iman (Data Lead):** Dataset audit, EDA, One-Class SVM, LOF review, error analysis, notebook cleanup & reproducibility.
- **Liliana (Modeling Lead):** Preprocessing pipeline, Autoencoder, final model + scaler export, model card.
- **Wissal (Deployment Lead):** Streamlit interface, `predict.py`, `explain.py`, OCSVM review, app integration & deployment, demo.
- **Fatima (Research Lead):** Engineered-feature study, Local Outlier Factor, Isolation Forest review, multi-model comparison charts, threshold study, final report PDF & master PPTX.

---

## Running the Streamlit Prototype Locally

```bash
cd interface_integrated/interface_code
pip install -r requirements.txt
streamlit run app.py
```

---

## Key Validation Visualizations (Sprint 2 – Sprint 4)

![Evaluation Protocol Overview](sprint2/figures/evaluation_protocol_overview.png)
*Baseline Isolation Forest verification on the validation split (`N=1,500`, `51` failures).*

![Cross-Model Validation Comparison](sprint4/figures/01_cross_model_roc_pr_validation.png)
*Cross-model validation ROC & PR comparison (`One-Class SVM PR-AUC=0.4013`, `GMM=0.3698`, `Isolation Forest=0.1237`, `Autoencoder=0.1005`; LOF pending).*
