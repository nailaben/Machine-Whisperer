# Section 16: Conclusion, Limitations, and Future Work

**Author:** Naila (Team Leader)  
**Sprint:** Sprint 5 – Report, Presentation and Submission  
**Report Section:** Section 16  

---

## 16.1 Project Summary & Conclusion
**Machine Whisperer** delivers an end-to-end, leakage-free semi-supervised predictive maintenance pipeline on the **AI4I 2020** industrial dataset (`10,000` observations, `3.39%` failure prevalence). By training strictly on healthy records (`6,763` normal rows, `random_state=42`) and separating validation (`1,500` rows, `51` failures) from held-out test evaluation (`1,500` rows, `51` failures), the workflow prevents data leakage from identifiers (`UDI`, `Product ID`) and failure-mode labels (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`).

Adding physically meaningful engineered features—**Temperature difference [K]** and **Power proxy** (`Torque × Rotational speed`)—measurably improved validation separability. Across the four evaluated Sprint 3 detectors (`One-Class SVM`, `GMM`, `Isolation Forest`, `Autoencoder`), **One-Class SVM** provisionally leads on validation (`PR-AUC = 0.4013`, `ROC-AUC = 0.9275`, `76.47%` recall at `FAR <= 10%`, `0.123 ms` latency), followed closely by **Gaussian Mixture (GMM)** (`PR-AUC = 0.3698`, `ROC-AUC = 0.8821`, `68.63%` recall at `FAR <= 10%`), awaiting final ratification on **4 December** (and Fatima's optional LOF if submitted).

> **[Insert after 5 Dec Sprint 4 Finalization]:** Based on the Multi-Criteria Decision Analysis (`Section 12`) and validation threshold calibration (`Section 13`), the final deployed model `[FINAL_MODEL_NAME_TBD]` with frozen threshold $\tau^* = \text{[TBD]}$ achieved `[FINAL_TEST_RECALL_TBD]` Recall, `[FINAL_TEST_PRECISION_TBD]` Precision, `[FINAL_TEST_FAR_TBD]` False-Alarm Rate, and `[FINAL_TEST_PRAUC_TBD]` PR-AUC on the held-out test set.

![MCDA Selection Summary](../sprint4/figures/03_mcda_weighted_scores.png)
*(See also [`sprint4/figures/03_mcda_weighted_scores.png`](../sprint4/figures/03_mcda_weighted_scores.png)) — Figure 1: Weighted MCDA model comparison driving final architecture selection.*

---

## 16.2 Methodological and Dataset Limitations
1. **Single-Row Tabular Observations (Not Vibration Time Series):** Each AI4I 2020 row is an **independent snapshot**, not a continuous high-frequency vibration or acoustic waveform. Models cannot observe temporal wear trajectories or FFT frequency harmonics.
2. **Synthetic Generation & Unobservable Random Failures (`RNF`):** Four failure modes (`TWF`, `HDF`, `PWF`, `OSF`) follow deterministic feature rules, whereas `RNF` (~0.1%) occurs randomly independent of sensor inputs and cannot be predicted from telemetry.
3. **Label Noise (`27` rows):** `9` rows have `Machine failure = 1` with zero failure-mode flags, and `18` rows have a failure-mode flag while `Machine failure = 0`.
4. **Correlation vs. Physical Causation (Section 8.2):** Per-feature deviation rankings explain model scores rather than proving physical root causes.

![Summary and Failure-Mode Predictability Limits](figures/01_project_summary_and_limits.png)
*Figure 2: (Left) Completed validation PR-AUC vs. the `0.034` random baseline; (Right) Validation failure-mode recall at `10% FAR` showing strong detection on rule-driven thermal/power/strain failures (`HDF`, `PWF`, `OSF`) vs. the fundamental observability ceiling on random `RNF` failures.*

---

## 16.3 Future Work
- **Real Vibration / Acoustic Benchmarks:** Extend the pipeline to **NASA IMS Bearing** (vibration RMS, kurtosis, FFT) and **MIMII** (pump/fan/valve audio) using sequence-aware models (1D-CNN / LSTM Autoencoders).
- **Online Threshold Feedback:** Continuously adapt $\tau^*$ from technician inspection outcomes (`TP` vs. `FP`).
- **CMMS Alert Integration:** Log real-time anomaly scores and top deviating features directly into plant maintenance workflows.
