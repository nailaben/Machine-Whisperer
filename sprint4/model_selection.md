# Model Selection Protocol & Decision Record

**Project:** Machine Whisperer – Predictive Maintenance via Anomaly Detection  
**Sprint:** Sprint 4 – Model Selection and Deployment (4 – 6 Dec 2026)  
**Author:** Naila (Team Leader) | **Benchmark Notebook:** [`model_selection_benchmark.ipynb`](model_selection_benchmark.ipynb)  
**Status:** **4 Models Evaluated (`206` validation runs in `results_log.csv`) — Provisional Winner: One-Class SVM (Iman); Runner-Up: GMM (Iman)**

---

## 1. Executive Summary & Evaluation Basis
Under our leakage-free semi-supervised evaluation protocol (`sprint2/evaluation_protocol.md`):
- All detectors were trained **exclusively on normal records** (`X_train.csv`, $y = 0$, $N = 6,763$).
- All tuning and comparison were conducted **strictly on the validation split** (`X_validation.csv`, $N = 1,500$: `1,449` normal + `51` failures, `3.40%` prevalence) with `random_state = 42`.
- `X_test.csv` ($N = 1,500$, `51` failures) remains untouched until threshold freezing and final test evaluation.
- Alongside **One-Class SVM** (`54` runs), **Isolation Forest** (`4` runs), and **Autoencoder** (`4` runs), **Gaussian Mixture (GMM)** (`144` runs by Iman) is logged in `sprint3/results_log.csv` (`206` runs total). *(Fatima's LOF has not been pushed yet; if submitted before 4 Dec, re-run `model_selection_benchmark.ipynb`.)*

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
| **Gaussian Mixture (GMM)** (Iman) | `Setting 59 (raw_no_type, K=6, full, reg=0.03)` | 0.8821 | 0.3698 | 0.3889 | 41.18% | 2.48% | 52.94% | 68.63% | 0.164 ms |
| **Isolation Forest** (Naila) | `Setting 4 (300 trees, samples=512, contam=0.08)` | 0.8079 | 0.1237 | 0.2059 | 27.45% | 4.90% | 27.45% | 41.18% | 13.787 ms |
| **Autoencoder** (Liliana) | `AE_04 (bottleneck=2, epochs=50, seed=42)` | 0.6803 | 0.1005 | 0.1690 | 11.76% | 0.97% | 19.61% | 31.37% | 0.126 ms |

---

## 4. Cross-Model Visualizations & Interpretation

![Cross-Model Validation ROC and PR Curves](figures/01_cross_model_roc_pr_validation.png)
*Figure 1: Validation ROC and Precision-Recall curves across all 4 completed detectors (`OCSVM PR-AUC = 0.4013`, `GMM = 0.3698`, `Isolation Forest = 0.1237`, `Autoencoder = 0.1005`). One-Class SVM and GMM dominate both curves.*

![Metrics and Latency Comparison](figures/02_cross_model_metrics_latency.png)
*Figure 2: Side-by-side comparison of PR-AUC, ROC-AUC, Best Validation F1, Recall @ FAR <= 10%, and single-sample CPU inference latency against the `20 ms` real-time budget (`0.123 ms` OCSVM, `0.126 ms` AE, `0.164 ms` GMM, `13.787 ms` IF-300).*

![MCDA Weighted Score Breakdown](figures/03_mcda_weighted_scores.png)
*Figure 3: Multi-Criteria Decision Analysis (`35% Recall / 25% Precision & FAR / 15% PR-AUC / 15% Latency / 10% Explainability`). One-Class SVM leads at `8.74 / 10`, followed by GMM (`7.89 / 10`).*

![Validation Score Separation](figures/04_validation_score_separation.png)
*Figure 4: Normal vs. Failure anomaly score density distributions on the validation split (`N=1,500`) across all 4 detectors. One-Class SVM and GMM produce clean right-tail separation for failure instances.*

---

## 5. MCDA Ranking & 4–8 December Handover Plan
- **Rank 1 (Primary Selected Candidate):** **One-Class SVM** (`8.74 / 10`) — highest `PR-AUC` (`0.4013`), `ROC-AUC` (`0.9275`), `76.47%` recall at `10% FAR`, `0.123 ms` CPU latency (`11` support vectors), and fast scaled-space perturbation explainability.
- **Rank 2 (Strong Density Alternative):** **Gaussian Mixture (GMM)** (`7.89 / 10`) — `PR-AUC = 0.3698`, `ROC-AUC = 0.8821`, `68.63%` recall at `10% FAR`, `0.164 ms` latency.
- **Rank 3 (Tree Fallback):** **Isolation Forest** (`6.14 / 10`) — `ROC-AUC = 0.8079`, `PR-AUC = 0.1237`, `13.787 ms` latency.
- **Rank 4:** **Autoencoder (`AE_04`)** (`6.09 / 10`) — `0.126 ms` forward pass and native residual explainability, limited by `bottleneck=2` capacity (`PR-AUC = 0.1005`).
- **Final Lock & Handover (Dec 4–8):**
  - **4 Dec:** Confirm final production model at selection meeting (plus LOF if submitted); Liliana exports final model + `scaler.joblib`.
  - **5 Dec:** Fatima runs `threshold_study.ipynb` on validation, freezes $\tau^*$, reports held-out test metrics; Iman runs `error_analysis.ipynb`.
  - **6 Dec:** Wissal integrates final model + $\tau^*$ + Section 8.2 explanations into `app.py` and deploys.
  - **7–8 Dec:** Team cleans notebooks, Fatima compiles final PDF & master PPTX, Naila verifies 8-point checklist & submits on Moodle (**8 Dec**).
