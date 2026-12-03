# Presentation Slides – Evaluation Protocol & Model Selection (Naila)

**Owner:** Naila (Team Leader)  
**Deck File:** [`naila_evaluation_selection_slides.pptx`](naila_evaluation_selection_slides.pptx) (ready to merge into Fatima's Master PPTX on 7–8 Dec)

---

### Slide 1: Evaluation Protocol & Leakage Prevention (Section 8.1)
- **Why Semi-Supervised?** Only `3.39%` failures (`339 / 10,000`) — accuracy is misleading (`96.6%` dummy catches `0%` failures).
- **Strict 3-Way Split (`random_state=42`):** Train (`6,763` normal-only) / Validation (`1,500`, `51` fail) / Held-out Test (`1,500`, `51` fail).
- **Zero Leakage:** `UDI`, `Product ID`, and `TWF/HDF/PWF/OSF/RNF` excluded from model features.
- **Visual:** `sprint2/figures/evaluation_split_distribution.png`

### Slide 2: Baseline Protocol Benchmark (Validation)
- Untuned Isolation Forest baseline (`100` trees, `contamination='auto'`) evaluated on validation: `Recall = 72.55%`, `FAR = 32.44%`, `ROC-AUC = 0.7860`, `PR-AUC = 0.1016`.
- Proves sensor deviations detect impending failures while highlighting why hyperparameter tuning & threshold calibration are critical.
- **Visual:** `sprint2/figures/evaluation_protocol_overview.png`

### Slide 3: Isolation Forest Tuning & Cost Sensitivity (Sprint 3)
- Tuned 4 settings strictly on validation (`Setting 4: 300 trees, samples=512, contam=0.08` leads IF at `PR-AUC = 0.1237`, `ROC-AUC = 0.8079`, `FAR = 8.90%`).
- Added Section 8.2 normal-reference perturbation explanation example.
- **Visual:** `sprint3/figures/02_roc_pr_curves_comparison.png`

### Slide 4: Model Selection Criteria (MCDA – 5 Pillars)
1. **Recall & Threshold Potential (35%)** — safety & downtime prevention.
2. **Precision & Low FAR (25%)** — target `FAR < 10%` against alert fatigue.
3. **PR-AUC (15%)** — minority-class ranking under 3.4% failure prevalence.
4. **CPU Latency (15%)** — `< 20 ms/sample` real-time Streamlit constraint.
5. **Explainability (10%)** — ranked deviating features (Section 8.2).

### Slide 5: Cross-Model Validation Comparison (4 Completed Detectors)
- **One-Class SVM (Iman):** `PR-AUC = 0.4013`, `ROC-AUC = 0.9275`, `Rec@10%FAR = 76.47%`, `0.123 ms` (**Rank #1**, MCDA `8.74/10`).
- **Gaussian Mixture (GMM) (Iman):** `PR-AUC = 0.3698`, `ROC-AUC = 0.8821`, `Rec@10%FAR = 68.63%`, `0.164 ms` (**Rank #2**, MCDA `7.89/10`).
- **Isolation Forest (Naila):** `PR-AUC = 0.1237`, `ROC-AUC = 0.8079`, `Rec@10%FAR = 41.18%`, `13.787 ms`.
- **Autoencoder (Liliana):** `PR-AUC = 0.1005`, `ROC-AUC = 0.6803`, `Rec@10%FAR = 31.37%`, `0.126 ms`.
- **Visuals:** `sprint4/figures/01_cross_model_roc_pr_validation.png` & `sprint4/figures/03_mcda_weighted_scores.png`

### Slide 6: Conclusion, Limitations & Future Work (Section 16)
- **Single-Row Tabular Limit:** AI4I 2020 is synthetic & one row per observation (**not** continuous vibration time series).
- **Random Failures (`RNF`):** Independent of machine telemetry; fundamentally undetectable from static sensor values.
- **Future Work:** NASA IMS Bearing & MIMII audio/vibration signals with FFT + sequence autoencoders.
- **Visual:** `sprint5/figures/01_project_summary_and_limits.png`
