# Model Selection Protocol & Interim Decision Record

**Project:** Machine Whisperer – Predictive Maintenance via Anomaly Detection  
**Sprint:** Sprint 4 – Model Selection and Deployment (4 – 6 Dec 2026)  
**Author:** Naila (Team Leader) | **Benchmark Notebook:** [`model_selection_benchmark.ipynb`](model_selection_benchmark.ipynb)  
**Status:** **Interim Benchmark Ready (3/4 Models Verified) — Awaiting Fatima's LOF (`train_lof.ipynb`) for Final Ratification on 4 Dec 2026**

---

## 1. Executive Summary & Evaluation Basis
Under our leakage-free semi-supervised evaluation protocol (`sprint2/evaluation_protocol.md`):
- All detectors were trained **exclusively on normal records** (`X_train.csv`, $y = 0$, $N = 6,763$).
- All tuning and comparison were conducted **strictly on the validation split** (`X_validation.csv`, $N = 1,500$: `1,449` normal + `51` failures, `3.40%` prevalence) with `random_state = 42`.
- `X_test.csv` ($N = 1,500$, `51` failures) remains untouched until threshold freezing and final test evaluation.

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
| **One-Class SVM** (Iman) | `Setting 4 (rbf, nu=0.001, gamma=0.01)` | **0.9275** | **0.4013** | **0.4737** | **52.94%** | **2.48%** | **64.71%** | **76.47%** | 0.178 ms |
| **Isolation Forest** (Naila) | `Setting 4 (300 trees, samples=512, contam=0.08)` | 0.8079 | 0.1237 | 0.2059 | 27.45% | 4.90% | 27.45% | 41.18% | 16.077 ms |
| **Autoencoder** (Liliana) | `AE_04 (bottleneck=2, epochs=50, seed=42)` | 0.6803 | 0.1005 | 0.1690 | 11.76% | 0.97% | 19.61% | 31.37% | **0.225 ms** |
| **LOF** (Fatima) | *Pending `train_lof.ipynb` (due 2–3 Dec)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 4. Cross-Model Visualizations & Interpretation

![Cross-Model Validation ROC and PR Curves](figures/01_cross_model_roc_pr_validation.png)
*Figure 1: Validation ROC and Precision-Recall curves computed from exported validation score files. One-Class SVM (`PR-AUC = 0.4013`, `ROC-AUC = 0.9275`) separates failures cleanly across the full operating curve, achieving ~11.8x random PR-AUC baseline.*

![Metrics and Latency Comparison](figures/02_cross_model_metrics_latency.png)
*Figure 2: Side-by-side comparison of PR-AUC, ROC-AUC, Best Validation F1, Recall @ FAR <= 10%, and single-sample CPU inference latency against the `20 ms` real-time budget. All three models satisfy real-time constraints (`0.225 ms` AE, `0.178 ms` OCSVM with 11 SVs, `16.077 ms` IF-300).*

![MCDA Weighted Score Breakdown](figures/03_mcda_weighted_scores.png)
*Figure 3: Multi-Criteria Decision Analysis (`35% Recall / 25% Precision & FAR / 15% PR-AUC / 15% Latency / 10% Explainability`). One-Class SVM leads provisionally at `8.74 / 10`, with LOF pending integration on 4 Dec.*

![Validation Score Separation](figures/04_validation_score_separation.png)
*Figure 4: Normal vs. Failure anomaly score density distributions on the validation split (`N=1,500`). One-Class SVM concentrates normal observations tightly near negative scores while pushing failure records into a distinct right-hand tail, explaining its superior threshold-calibration potential.*

---

## 5. Provisional MCDA Scoring & 4 December Finalization Plan
- **Rank 1 (Provisional Leader):** **One-Class SVM** (`8.74 / 10`) — highest `PR-AUC` (`0.4013`), `ROC-AUC` (`0.9275`), `76.47%` recall at `10% FAR`, `0.178 ms` latency (`11` support vectors), and fast scaled-space perturbation explainability (~1.8 ms for 10 features).
- **Rank 2 (Provisional Fallback):** **Isolation Forest** (`6.14 / 10`) — tree-based alternative (`ROC-AUC = 0.8079`, `16.077 ms` latency).
- **Rank 3:** **Autoencoder** (`6.09 / 10`) — fast forward pass (`0.225 ms`) and native squared-residual explainability, limited by `bottleneck=2` capacity (`PR-AUC = 0.1005`).
- **Final Lock (4 Dec):** Add Fatima's LOF runs on 3–4 Dec, ratify final production model, hand off `scaler.joblib` + scores on **4 Dec**, run Fatima's `threshold_study.ipynb` + Iman's `error_analysis.ipynb` on **5 Dec**, deploy Wissal's app on **6 Dec**, compile final PDF/PPTX on **7 Dec**, and submit on Moodle on **8 Dec**.
