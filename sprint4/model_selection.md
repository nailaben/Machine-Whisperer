# Model Selection Protocol & Decision Record

**Project:** Machine Whisperer – Predictive Maintenance via Anomaly Detection  
**Sprint:** Sprint 4 – Model Selection and Deployment (4 – 6 Dec 2026)  
**Author:** Naila | **Benchmark Notebook:** [`model_selection_benchmark.ipynb`](model_selection_benchmark.ipynb)
**Status:** **FINAL SELECTION: One-Class SVM (OCSVM), confirmed 5 Dec 2026.** Model selection and threshold freezing used validation data; held-out test results are reported separately.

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
| **One-Class SVM — FINAL** (Iman) | `Setting 4 (rbf, nu=0.001, gamma=0.01)` | **0.9275** | **0.4013** | **0.4737** | **52.94%** | **2.48%** | **64.71%** | **76.47%** | **0.123 ms** |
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

## 5. Final Selection and Rationale
- **Final selected model: One-Class SVM (OCSVM), RBF, `nu=0.001`, `gamma=0.01`.** It has the strongest validation PR-AUC (`0.4013`) of the five compared models, the strongest recall under the 5% false-alarm cap (`64.71%`), and low measured inference latency (`0.123 ms/sample`). At the 10% FAR cap it ties LOF on recall (`76.47%`), while LOF has lower PR-AUC (`0.3850`) and indicative latency of `22.883 ms`, above the 20 ms target. The test set was not used to choose the model or threshold.
- **Held-out test results at the frozen validation threshold:** threshold `-0.2489298107524287`; ROC-AUC `0.9384`, PR-AUC `0.4567`, recall `56.86%`, precision `31.18%`, F1 `0.4028`, and FAR `4.42%` (below the 5% cap). These results support the choice for anomaly screening while documenting that 22 of 51 failures were missed.
- The original four-model MCDA score (`8.74/10`) remains a historical four-model result, not a five-model ranking.
- **Alternatives:** GMM remains the strongest density-based alternative (`PR-AUC = 0.3698`, `ROC-AUC = 0.8821`); Isolation Forest and Autoencoder remain documented fallbacks. The legacy four-model MCDA scores are historical and are not used as a complete five-model ranking.

## 6. Remaining Handover Plan (Dec 6–8)
- **6 Dec:** Wissal verifies the integrated app, completes the Section 8.2 explanation and non-causal disclaimer, then prepares deployment and demo video.
- **7 Dec:** Team reruns notebooks and finalizes dependencies; Fatima compiles the final PDF and master PPTX.
- **8 Dec:** Naila completes the checklist and submits the deliverables on Moodle.
