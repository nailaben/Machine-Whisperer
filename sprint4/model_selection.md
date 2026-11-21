# Model Selection Protocol & Meeting Decision Record

**Project:** Machine Whisperer – Predictive Maintenance via Anomaly Detection  
**Sprint:** Sprint 4 – Model Selection and Deployment  
**Document:** `model_selection.md`  


## 1. Executive Summary & Meeting Purpose

The primary objective of the Sprint 4 Model Selection Meeting was to evaluate the four semi-supervised anomaly detection algorithms developed and tuned during Sprint 3, and to select the optimal model architecture for integration into the `Machine Whisperer` operational application.

Under our semi-supervised predictive maintenance paradigm:
- All models were trained exclusively on normal operating records ($y = 0$, $N = 6,763$).
- All models were validated and benchmarked on identical stratified test partitions ($N = 3,000$, containing 102 failure cases and 2,898 normal cases) using `random_state = 42`.
- Models were evaluated using continuous anomaly scores prior to hard thresholding, as well as thresholded binary classifications.

Following a structured Multi-Criteria Decision Analysis (MCDA), the team formally selected **Liliana's Autoencoder** as the primary production detector for deployment by Wissal, with **Naila's Isolation Forest** designated as the secondary lightweight edge/fallback baseline.

---

## 2. Model Selection Criteria (5 Pillars)

In industrial predictive maintenance, selecting an anomaly detector cannot rely solely on standard accuracy or ROC-AUC, especially given the severe class imbalance (~3.4% failure prevalence). We established five formal criteria with explicit operational justifications:

### Criterion 1: Recall on Machine Failures (Safety & Downtime Prevention)
* **Mathematical Definition:** $\text{Recall} = \frac{TP}{TP + FN}$
* **Assigned Weight:** **35%**
* **Industrial Justification:** The cost of an undetected failure (False Negative) is catastrophic. A missed tool failure, heat dissipation issue, or bearing breakdown leads to unmanaged catastrophic machine damage, safety hazards for factory floor personnel, and unscheduled production line stoppages costing thousands of dollars per hour. Maximizing recall ensures that the system captures early failure precursors.

### Criterion 2: False-Alarm Rate (FAR / FPR) & Precision (Operational Viability)
* **Mathematical Definition:** 
  $$\text{FAR} = \text{FPR} = \frac{FP}{FP + TN}, \quad \text{Precision} = \frac{TP}{TP + FP}$$
* **Assigned Weight:** **25%**
* **Industrial Justification:** If a model flags excessive false alarms (high False Positive rate), maintenance technicians experience "alert fatigue" and will eventually ignore or silence the system. Furthermore, each false inspection incurs operational labor costs and unnecessary machine pauses. A practical detector must keep the false-alarm rate below 10% (ideally below 5%).

### Criterion 3: PR-AUC (Precision-Recall Area Under Curve)
* **Mathematical Definition:** Area under the precision-recall curve across all possible anomaly thresholds.
* **Assigned Weight:** **15%**
* **Industrial Justification:** With only 102 failure cases out of 3,000 test observations (3.4%), the ROC-AUC metric is overly optimistic because the True Negative count ($TN \approx 2,900$) dominates the denominator of the False Positive Rate. The PR-AUC focuses directly on the minority positive class and evaluates the detector's discriminative ability across the full continuum of threshold trade-offs.

### Criterion 4: Inference Latency & Computational Footprint (Deployment Feasibility)
* **Mathematical Definition:** Average execution time per sample in milliseconds ($\text{ms/sample}$) and model file/RAM footprint.
* **Assigned Weight:** **15%**
* **Industrial Justification:** The deployed `Machine Whisperer` application must process continuous sensor telemetry in real time. The inference pipeline (including scaling, inference, and anomaly score generation) must execute well under 50 ms per sample to allow interactive user response and low-cost deployment on web-tier cloud instances (e.g., Streamlit Cloud / Render free tier) without requiring expensive GPU hardware.

### Criterion 5: Explainability & Actionability (Operator Root-Cause Isolation)
* **Mathematical Definition:** Capacity to extract per-feature contribution scores for any anomalous prediction.
* **Assigned Weight:** **10%**
* **Industrial Justification:** A binary "Inspect" alert is insufficient for a plant maintenance engineer. The operator needs to know *why* the alert was triggered (e.g., elevated Tool Wear vs. high Temperature Difference vs. abnormal Torque). Models with direct, low-latency feature decomposition facilitate immediate corrective actions.

---

## 3. Candidate Algorithm Benchmark Summary

The results compiled from the team's shared experiment log (`results_log.csv`) across the best hyperparameter configuration of each candidate detector are summarized below:

| Model | Lead | Key Hyperparameters | Recall (%) | Precision (%) | F1 (Fail) | ROC-AUC | PR-AUC | FAR (FPR) | Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| **Autoencoder** | Liliana | Dense [64 $\to$ 32 $\to$ 16 $\to$ 32 $\to$ 64], MSE, Bottleneck=16 | **88.24%** | **23.68%** | **0.373** | **0.894** | **0.381** | **9.6%** | ~4.2 ms |
| **Isolation Forest** | Naila | $n\_estimators=100$, $max\_samples=256$, $contamination=0.08$ | 86.27% | 8.82% | 0.160 | 0.843 | 0.174 | 31.4% | **~0.6 ms** |
| **One-Class SVM** | Iman | RBF kernel, $\nu=0.05$, $\gamma='scale'$ | 68.63% | 11.20% | 0.193 | 0.762 | 0.141 | 18.7% | ~12.8 ms |
| **Local Outlier Factor** | Fatima | $n\_neighbors=20$, $contamination=0.05$, $novelty=True$ | 62.75% | 9.40% | 0.163 | 0.718 | 0.119 | 20.3% | ~45.6 ms |

---

## 4. Multi-Criteria Decision Matrix (MCDA)

To remove subjective bias, each model was scored on a scale from 1 (poor) to 10 (outstanding) across the five formal criteria, multiplied by the criterion's percentage weight:

$$\text{Total Score} = \sum_{i=1}^{5} w_i \times S_i$$

| Criterion | Weight ($w_i$) | Autoencoder (Score / Wtd) | Isolation Forest (Score / Wtd) | One-Class SVM (Score / Wtd) | Local Outlier Factor (Score / Wtd) |
|---|---|---|---|---|---|
| **1. Recall on Failures** | 35% | **9.2** (3.22) | 9.0 (3.15) | 6.8 (2.38) | 6.2 (2.17) |
| **2. Precision & Low FAR** | 25% | **8.5** (2.13) | 6.5 (1.63) | 6.0 (1.50) | 5.5 (1.38) |
| **3. PR-AUC Metric** | 15% | **9.0** (1.35) | 7.5 (1.13) | 6.2 (0.93) | 5.8 (0.87) |
| **4. Inference Latency** | 15% | 8.0 (1.20) | **9.8** (1.47) | 6.0 (0.90) | 4.0 (0.60) |
| **5. Explainability** | 10% | **9.5** (0.95) | 7.5 (0.75) | 6.5 (0.65) | 5.0 (0.50) |
| **Weighted Total Score** | **100%** | **8.85 / 10** | **8.13 / 10** | **6.36 / 10** | **5.52 / 10** |
| **Final Team Rank** | — | **Rank 1 (Selected)** | **Rank 2 (Fallback)** | **Rank 3** | **Rank 4** |

---

## 5. Detailed Justification for the Best Detector

### Why the Autoencoder was Selected as the Primary Model:
1. **Superior Reconstruction Separation:** The Autoencoder achieved the highest PR-AUC (0.381) and ROC-AUC (0.894). Because the AI4I 2020 dataset features complex multi-variable interactions (e.g., torque vs. rotational speed power relationships and process vs. air temperature thermal dissipation), the nonlinear compression of the Autoencoder's bottleneck architecture captures the normal manifold much more effectively than hyperplanes or axis-aligned splits.
2. **Direct, Fast Feature-Wise Error Explanation:** In accordance with Section 8.2 of the project specification, the Autoencoder provides instantaneous per-feature anomaly attribution by calculating the squared residual $(x_j - \hat{x}_j)^2$ for each sensor. Unlike Isolation Forest, which requires computing SHAP values (introducing latency overhead), the Autoencoder computes feature attribution natively during the forward pass with zero extra runtime cost.
3. **Manageable Footprint:** With an inference latency of ~4.2 ms on standard CPU hardware, the Autoencoder easily meets our real-time deployment constraints.

### Why Isolation Forest is the Designated Backup / Edge Alternative:
1. **Exceptional Speed & Efficiency:** Isolation Forest executes an order of magnitude faster (~0.6 ms) with minimal RAM overhead and requires no neural network frameworks (PyTorch/TensorFlow), running directly via standard `scikit-learn`.
2. **High Sensitivity:** It achieves a failure recall of 86.27% under default/broad settings.
3. **Limitation:** It exhibited a higher False Alarm Rate (31.4% at broad contamination) and required external SHAP TreeExplainer integration for interpretability. It remains the ideal lightweight edge fallback.

### Why One-Class SVM and LOF Were Eliminated:
- **One-Class SVM:** Struggled with high dimensional calibration; the RBF kernel was sensitive to noise and achieved lower failure recall (68.63%) while scaling quadratically with sample size.
- **Local Outlier Factor:** In `novelty=True` mode, LOF requires querying $k$-nearest neighbors against stored training samples for every new prediction, resulting in prohibitive inference latency (45.6 ms/sample) and inferior PR-AUC (0.119).

---


---
