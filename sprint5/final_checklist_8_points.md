# Sprint 5 Final Checklist Against the 8 Brief Points & Section 8.3

**Owner:** Naila (Team Leader)  
**Target Submission Deadline:** **8 December 2026**  
**Last Audited:** 5 December 2026

---

## A. 8-Point Brief Checklist

| # | Requirement | Owner(s) | Current Repo Status | Verification Notes |
|---|---|---|---|---|
| 1 | **Problem definition, AI4I 2020 dataset & normal-only semi-supervised formulation** | Naila, Iman | **DONE** | `sprint1/project_definition.md`, `sprint1/dataset_audit.md`, `sprint1/main_notebook.ipynb` |
| 2 | **EDA (before preprocessing) & leakage-free preprocessing + engineered features** | Iman, Liliana, Fatima | **DONE** | `sprint2/eda1.ipynb`, `feature_check.ipynb`, `preprocessing.ipynb`; deployment scaler and encoder are present in `sprint3/models/`. |
| 3 | **Evaluation protocol (precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, fixed seed=42)** | Naila, Liliana | **DONE** | `sprint2/evaluation_protocol.ipynb`, `.md`, `.docx`, `_results.json` (verified on validation split; test untouched). |
| 4 | **Train & compare 4+ anomaly detectors (OCSVM, GMM, IF, AE; LOF available separately)** | Naila, Iman, Liliana, Fatima | **4 benchmarked; LOF tuned separately** | 206 runs logged in `sprint3/results_log.csv`: GMM (144 runs), OCSVM (54 runs), IF (4 runs), AE (4 runs). LOF results and selected artifact are in `sprint3/lof_tuning_results.csv`, `lof_best_summary.json`, and `models/lof_best.joblib`. |
| 5 | **Model selection criteria & threshold study (selected on validation, frozen before test)** | Naila, Liliana, Fatima | **DONE — final OCSVM selected** | Five-model validation comparison and selection are documented in `sprint4/model_selection.md`. OCSVM leads on PR-AUC and recall at FAR ≤5%; threshold is frozen in `sprint4/frozen_threshold.json`. |
| 6 | **Held-out test evaluation & error analysis by failure type (TWF, HDF, PWF, OSF, RNF)** | Fatima, Iman | **DONE** | Frozen-threshold results are in `sprint4/test_results.json`; failure-type analysis and missed failures are in `sprint4/error_analysis_by_type.csv` and `error_missed_failures.csv`. |
| 7 | **Explainable application (`Normal` / `Inspect`, score, most deviating parameters) & deployment** | Wissal | **MODEL INTEGRATED; APP VERIFICATION / DEPLOYMENT PENDING** | Streamlit calls `sprint4/deployment/final_model.py` and uses the frozen threshold. Remaining: verify app interactively, confirm explanation disclaimer, deploy and record demo. |
| 8 | **Final report PDF (with AI4I 2020 single-row limit), PPTX slides, clean notebooks & Moodle upload** | All (Fatima compiles, Naila submits) | **IN PROGRESS** | Naila's sections (Sec 4, Sec 6, Sec 12, Sec 16) + evaluation/selection slides prepared. Final assembly **7 Dec**, Moodle upload **8 Dec morning**. |

---

## B. Section 8.3 Mandatory Verification Checks
- [x] Data-splitting strategy (`70/15/15`, `random_state=42`) and split counts (`6,763 normal train`, `1,500 val / 51 failures`, `1,500 test / 51 failures`) documented.
- [x] Leakage-free validation tuning verified in `evaluation_protocol.ipynb`, `train_isolation_forest.ipynb`, `train_ocsvm.ipynb`, `train_gmm.ipynb`, and `train_autoencoder.ipynb`.
- [x] Frozen alert threshold $\tau^*$ recorded from validation sweep before single-pass test evaluation *(Fatima – 5 Dec)*.
- [x] Final test metrics reported under frozen $\tau^*$ *(Fatima – 5 Dec)*.
- [ ] Explanation module implemented and tested on at least one anomalous observation with non-causal disclaimer *(Wissal – 3–6 Dec)*.
- [ ] All notebooks re-run cleanly top-to-bottom + `requirements.txt` & demo video ready *(Iman, Liliana, Fatima, Wissal – 7 Dec)*.
