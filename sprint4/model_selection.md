# Model Selection Protocol & Decision Record

**Project:** Machine Whisperer – Predictive Maintenance via Anomaly Detection  
**Sprint:** Sprint 4 – Model Selection and Deployment (4 – 6 Dec 2026)  
**Author:** Naila | **Benchmark Notebook:** [`model_selection_benchmark.ipynb`](model_selection_benchmark.ipynb)
**Status:** **Naila's provisional selection (4 Dec 2026): One-Class SVM (OCSVM).** LOF validation scores have now been compared at matched FAR limits; review the evidence below before treating this as a final selection.

---

## 1. Executive Summary & Evaluation Basis
Under our leakage-free semi-supervised evaluation protocol (`sprint2/evaluation_protocol.md`):
- All detectors were trained **exclusively on normal records** (`X_train.csv`, $y = 0$, $N = 6,763$).
- All tuning and comparison were conducted **strictly on the validation split** (`X_validation.csv`, $N = 1,500$: `1,449` normal + `51` failures, `3.40%` prevalence) with `random_state = 42`.
- `X_test.csv` ($N = 1,500$, `51` failures) remains untouched until threshold freezing and final test evaluation.
- Alongside **One-Class SVM** (`54` runs), **Isolation Forest** (`4` runs), **Autoencoder** (`4` runs), and **Gaussian Mixture (GMM)** (`144` runs by Iman), LOF tuning results and validation scores are present in `sprint3/lof_tuning_results.csv` and `sprint3/scores/lof_scores_validation.csv`; its selected model is saved as `sprint3/models/lof_best.joblib`. LOF was not included in the original cross-model table or MCDA score. The matched-FAR validation comparison below is supplemental and does not replace a full latency/explainability assessment.

---

## 2. Model Selection Criteria (5 Pillars)
1. **Recall on Failures & Threshold Potential (35%):** Primary safety priority to catch catastrophic breakdowns.
2. **False-Alarm Rate (FAR < 10%) & Precision (25%):** Controls technician alert fatigue and manual inspection overhead.
3. **PR-AUC (15%):** Unbiased minority-class ranking under `3.40%` failure prevalence.
4. **CPU Inference Latency & Footprint (15%):** Must run under `20 ms/sample` on commodity CPU hardware.
5. **Explainability (10%, Section 8.2):** Direct or model-agnostic per-feature deviation rankings.

---

## 3. Verified Validation Benchmark (`sprint3/results_log.csv` & Exported Validation Scores)

| Model (Lead) | Selected Validation Config | ROC-AUC | PR-AUC | Best Val F1 | Rec @ Best F1 | FAR @ Best F1 | Rec @ FAR <= 5% | Rec @ FAR <= 10% | CPU Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **One-Class SVM** (Iman) | `Setting 4 (rbf, nu=0.001, gamma=0.01)` | **0.9275** | **0.4013** | **0.4737** | **52.94%** | **2.48%** | **64.71%** | **76.47%** | **0.123 ms** |
| **Local Outlier Factor (LOF)** (Fatima) | `Setting 36 (no_type, n_neighbors=30, metric=manhattan)` | 0.8988 | 0.3850 | 0.3797 | 29.41% | 0.90% | 52.94% | 76.47% | 22.883 ms* |
| **Gaussian Mixture (GMM)** (Iman) | `Setting 59 (raw_no_type, K=6, full, reg=0.03)` | 0.8821 | 0.3698 | 0.3889 | 41.18% | 2.48% | 52.94% | 68.63% | 0.164 ms |
| **Isolation Forest** (Naila) | `Setting 4 (300 trees, samples=512, contam=0.08)` | 0.8079 | 0.1237 | 0.2059 | 27.45% | 4.90% | 27.45% | 41.18% | 13.787 ms |
| **Autoencoder** (Liliana) | `AE_04 (bottleneck=2, epochs=50, seed=42)` | 0.6803 | 0.1005 | 0.1690 | 11.76% | 0.97% | 19.61% | 31.37% | 0.126 ms |

*LOF latency was measured on the saved single-sample artifact in the current environment over five calls; treat it as indicative, not directly comparable to the 500-call benchmark. It is above the project's 20 ms target and should be remeasured under identical conditions before final selection. The LOF row's F1, recall and FAR use the same best-F1 threshold sweep as the other models; this differs from the single default operating point summarized in `sprint3/lof_best_summary.json` (recall `7.84%`, precision `80%`). At FAR near 5%, LOF recall is `52.94%` (FAR `4.90%`) vs OCSVM `64.71%` (FAR `4.90%`); near 10%, both reach `76.47%` recall (LOF FAR `9.94%`, OCSVM `8.97%`). OCSVM also has higher PR-AUC.

---

## 4. Cross-Model Visualizations & Interpretation

![Cross-Model Validation ROC and PR Curves](figures/01_cross_model_roc_pr_validation.png)
*Figure 1: Original validation curves for the four detectors in the initial benchmark; LOF has now been added to the table above, but these plots have not yet been regenerated.*

![Metrics and Latency Comparison](figures/02_cross_model_metrics_latency.png)
*Figure 2: Original metric/latency plot for the four initial benchmark models. LOF is not shown; its indicative latency in the table is above the `20 ms` target and must be remeasured consistently.*

![MCDA Weighted Score Breakdown](figures/03_mcda_weighted_scores.png)
*Figure 3: Original Multi-Criteria Decision Analysis for the four initial benchmark models. LOF is not included, so `8.74 / 10` is not a five-model ranking.*

![Validation Score Separation](figures/04_validation_score_separation.png)
*Figure 4: Normal vs. Failure anomaly score density distributions on the validation split (`N=1,500`) across all 4 detectors. One-Class SVM and GMM produce clean right-tail separation for failure instances.*

---

## 5. MCDA Ranking & 4–8 December Handover Plan
- **Provisional lead:** **One-Class SVM** (`8.74 / 10` in the original four-model MCDA) — highest PR-AUC among the five table rows (`0.4013`), `ROC-AUC = 0.9275`, `76.47%` recall at `10% FAR`, and `0.123 ms` CPU latency (`11` support vectors). LOF ties its recall near 10% FAR but has lower PR-AUC and indicative latency above the `20 ms` budget. Remeasure LOF consistently and complete its explainability assessment before final lock.
- **Rank 2 (Strong Density Alternative):** **Gaussian Mixture (GMM)** (`7.89 / 10`) — `PR-AUC = 0.3698`, `ROC-AUC = 0.8821`, `68.63%` recall at `10% FAR`, `0.164 ms` latency.
- **Rank 3 (Tree Fallback):** **Isolation Forest** (`6.14 / 10`) — `ROC-AUC = 0.8079`, `PR-AUC = 0.1237`, `13.787 ms` latency.
- **Rank 4:** **Autoencoder (`AE_04`)** (`6.09 / 10`) — `0.126 ms` forward pass and native residual explainability, limited by `bottleneck=2` capacity (`PR-AUC = 0.1005`).
- **Final Lock & Handover (Dec 4–8):**
  - **4 Dec (provisional decision):** Naila prefers One-Class SVM based on the highest PR-AUC among the compared OCSVM, LOF and GMM results (`0.4013` vs. `0.3850` and `0.3698`) and stronger recall near the 5% FAR cap. The original MCDA rank and cross-model plots excluded LOF, so the score `8.74/10` is not a fully LOF-inclusive ranking. Liliana: prepare the OCSVM deployment model with its matching scaler and model card, pending final lock; verify inference features and preprocessing match training.
  - **5 Dec:** Fatima runs `threshold_study.ipynb` on validation, freezes $\tau^*$, reports held-out test metrics; Iman runs `error_analysis.ipynb`.
  - **6 Dec:** Wissal integrates final model + $\tau^*$ + Section 8.2 explanations into `app.py` and deploys.
  - **7–8 Dec:** Team cleans notebooks, Fatima compiles final PDF & master PPTX, Naila verifies 8-point checklist & submits on Moodle (**8 Dec**).
