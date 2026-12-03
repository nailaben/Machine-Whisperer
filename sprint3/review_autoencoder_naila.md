# Peer Review Report – Autoencoder (`train_autoencoder.ipynb`)

**Reviewer:** Naila (Team Leader)  
**Author:** Liliana (Modeling Lead)  
**Sprint:** Sprint 3 – Training and Experiments  
**Review Date:** 1 December 2026  

---

## 1. Reproducibility & Execution Check
- **Top-to-Bottom Rerun:** Executed `sprint3/train_autoencoder.ipynb` in an isolated copy via `jupyter nbconvert --to notebook --execute` (`PyTorch 2.15.0+cpu`, CPU device).
- **Status:** **PASS** — all code cells executed cleanly without error and reproduced the exact validation results and generated artifacts:
  - `models/autoencoder_best.pth`
  - `scores/autoencoder_scores_validation.csv` (`1,500` rows)
  - `scores/autoencoder_scores_test.csv` (`1,500` rows)
  - `results_log.csv` (4 `Autoencoder` rows safely upserted without overwriting other algorithms)

---

## 2. Protocol Compliance Check (Section 8.1)
- **Normal-Only Training:** Verified via `assert (y_train == 0).all()` on `X_train.csv` (`6,763` rows, `10` features). **PASS.**
- **Leakage Checks:** Confirmed zero NaNs/Infs and identical column alignment (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Temperature difference [K]`, `Power proxy`, `Type_L`, `Type_M`, `Type_H`). **PASS.**
- **Validation-Only Tuning & Test Isolation:** All 4 settings (`AE_01`–`AE_04`) were trained and evaluated strictly on `X_validation.csv` (`1,500` rows, `51` failures). `X_test.csv` was loaded only in Cell 14 to export anomaly scores without computing test metrics. **PASS.**

---

## 3. Verified Validation Results

| Setting | Bottleneck | Epochs | Seed | ROC-AUC | PR-AUC | Recall (Best Val F1) | Precision | F1 (Failure) | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `AE_01` | 4 | 30 | 101 | 0.6617 | **0.1238** | **0.2157** | 0.1833 | **0.1982** | 11 / 49 / 40 / 1400 |
| `AE_02` | 2 | 30 | 102 | 0.6512 | 0.0784 | 0.1765 | 0.1552 | 0.1651 | 9 / 49 / 42 / 1400 |
| `AE_03` | 4 | 50 | 103 | 0.5744 | 0.0557 | 0.1569 | 0.0825 | 0.1081 | 8 / 89 / 43 / 1360 |
| `AE_04` | 2 | 50 | 42 | **0.6803** | 0.1005 | 0.1176 | **0.3000** | 0.1690 | 6 / 14 / 45 / 1435 |

---

## 4. Constructive Technical Feedback (Action Items Before Sprint 4)
1. **Schema Alignment on Validation Scores:** `scores/autoencoder_scores_validation.csv` currently has columns `['anomaly_score', 'y_true']`, whereas `autoencoder_scores_test.csv`, `ocsvm_scores_*.csv`, and `iforest_scores_*.csv` include `['UDI', 'anomaly_score', 'y_true']`. Adding `meta_val['UDI']` to `autoencoder_scores_validation.csv` will keep Fatima's `threshold_study.ipynb` uniform across models.
2. **Consistency Between Best-Model Export (`AE_04`) and PR-AUC Ranking (`AE_01`):** Cell 11 exports `AE_04` (`ROC-AUC=0.6803`, `seed=42`), whereas Cell 16 selects `AE_01` (`PR-AUC=0.1238`) as best by `PR-AUC`. Either export `AE_01` or explicitly note that `AE_04` was chosen based on `ROC-AUC` + protocol `seed=42`.
3. **Architecture Capacity Note:** Compressing 10 features down to `bottleneck=2` (`10 -> 8 -> 2 -> 8 -> 10`) yields `PR-AUC = 0.1005–0.1238`, which is currently below `One-Class SVM` (`PR-AUC = 0.4013`) and roughly similar to `Isolation Forest` (`PR-AUC = 0.1237`). If time permits before Sprint 4 selection (4 Dec), testing a slightly wider architecture (e.g., `10 -> 16 -> 6 -> 16 -> 10` or `bottleneck=6` with `seed=42`) could improve reconstruction separation.
4. **Scaler Export for Deployment:** Remember to export the fitted `StandardScaler` / preprocessing metadata from `sprint2/preprocessing.ipynb` so Wissal can run real-time inference in `predict.py`.

---

## 5. Overall Assessment
Clean, well-structured, fully reproducible notebook adhering strictly to the normal-only semi-supervised protocol and zero-leakage test isolation. **Approved by Reviewer (Naila).**


---

## 6. Verification Visualization

![Autoencoder Validation Comparison](figures/ae_review_validation_comparison.png)
*Figure 1: Verified validation ROC-AUC, PR-AUC, and Failure F1 across `AE_01`–`AE_04` compared against One-Class SVM best validation PR-AUC (`0.4013`), confirming the peer-review recommendation to evaluate wider bottleneck capacity.*
