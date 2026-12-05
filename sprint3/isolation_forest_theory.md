# Section 6: Isolation Forest – Theory, Tuning Visualizations & Analysis

**Author:** Naila (Team Leader) | **Reviewer:** Fatima  
**Notebook:** [`train_isolation_forest.ipynb`](train_isolation_forest.ipynb)

---

## 1. Algorithm Theory
Isolation Forest (Liu et al., 2008) isolates rare, unusual machine states via recursive random axis-aligned partitions across $t$ Isolation Trees (`iTrees`) built on subsamples of size $\psi$:
- Path length $h(x)$ is normalized by the expected unsuccessful BST depth $c(n) = 2H(n-1) - \frac{2(n-1)}{n}$ to produce anomaly score $s(x, n) = 2^{-E(h(x))/c(n)}$.
- Subsampling (`max_samples`) mitigates both **swamping** and **masking** while maintaining $O(t \cdot \psi \log \psi)$ training complexity.

## 2. Validation Tuning Benchmark (`N = 1,500`, `51` Failures)

| Configuration | Recall | Precision | FAR | F1 (Failure) | ROC-AUC | PR-AUC | TP / FP | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Setting 1 (Auto Baseline)` | 72.55% | 7.30% | 32.44% | 0.1326 | 0.7860 | 0.1016 | 37 / 470 | 5.74 ms |
| `Setting 2 (Prior 0.034)` | 17.65% | 13.24% | 4.07% | 0.1513 | 0.7860 | 0.1016 | 9 / 59 | 5.29 ms |
| `Setting 3 (Samples 128)` | 19.61% | 10.64% | 5.80% | 0.1379 | 0.7819 | 0.0919 | 10 / 84 | 10.82 ms |
| `Setting 4 (Production Ensemble 300)` | 37.25% | 12.84% | 8.90% | 0.1910 | 0.8079 | 0.1237 | 19 / 129 | 16.83 ms |

## 3. Visualizations & Analysis

![Confusion Matrices](figures/01_confusion_matrices_comparison.png)
*Figure 1: Validation confusion matrices across the 4 Isolation Forest configurations.*

![ROC and PR Curves](figures/02_roc_pr_curves_comparison.png)
*Figure 2: Validation ROC (`0.808` max) and PR curves (`0.124` max) showing `Setting 4` superiority.*

![Metrics Trade-off](figures/03_metrics_tradeoff_barchart.png)
*Figure 3: Trade-off between Recall, Precision, FAR, and Failure F1 on validation.*

![Failure Mode Recall](figures/04_iforest_failure_mode_recall.png)
*Figure 4: Validation sensitivity across `TWF`, `HDF`, `PWF`, `OSF`, and `RNF`.*

![Cost Curve](figures/05_cost_optimization_curve.png)
*Figure 5: Cost-sensitive threshold optimization on validation (`C_FN=$5,000`, `C_FP=$150`).*

![Explanation Example](figures/06_iforest_anomaly_explanation_example.png)
*Figure 6: Section 8.2/8.3 individual anomaly explanation via normal-median feature perturbation.*

## 4. Strengths & Limitations
- **Strengths:** Fast $O(t \cdot \psi \log \psi)$ training, sub-20 ms inference, zero label requirement during fit.
- **Limitations:** Axis-aligned splits require engineered features (`Temperature difference [K]`, `Power proxy`) to capture diagonal interactions; default `contamination='auto'` produces ~32.4% FAR; requires SHAP or perturbation for feature-level attribution; `PR-AUC=0.1237` trails One-Class SVM (`0.4013`).
