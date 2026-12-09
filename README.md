<div align="center">

# ⚙️ Machine Whisperer

### Anomaly Detection for Predictive Maintenance using Semi-Supervised Learning

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://machine-whisperer-kj4svyfcqqyggkxd98qeld.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-One--Class%20SVM-F7931E?logo=scikitlearn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-AI4I%202020-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

**[🚀 Launch the App](https://machine-whisperer-kj4svyfcqqyggkxd98qeld.streamlit.app/)** · **[📄 Technical Report](./main_rapport.pdf)**

<img src="assets/interface.jpg" alt="Machine Whisperer interface" width="85%">

</div>

---

## Overview

Machine failures are rare but costly, and failure examples are scarce compared with normal operating data. **Machine Whisperer** learns the normal behaviour of a machine from its sensor readings and raises an alert when a new reading deviates from it, so inspections can be planned before a failure occurs.

- Five anomaly detectors trained on **normal observations only** and compared under one protocol.
- Alert threshold chosen on validation data under a **5 % false-alarm constraint**, then frozen.
- A web app that returns **Normal / Inspect**, an anomaly score and the three most deviating parameters.

## Live Demo

| Web App | Scan to Open |
|:--|:--:|
| **[Open Machine Whisperer](https://machine-whisperer-kj4svyfcqqyggkxd98qeld.streamlit.app/)** | <img src="assets/Machine-Whisperer-QR.png" alt="QR code" width="140"> |

<table>
  <tr>
    <td align="center"><b>Anomaly → Inspect</b></td>
    <td align="center"><b>Normal operation</b></td>
  </tr>
  <tr>
    <td><img src="assets/prediction_failure.jpg" alt="Anomaly prediction"></td>
    <td><img src="assets/prediction_normal.jpg" alt="Normal prediction"></td>
  </tr>
</table>

## Results

**Detector comparison (validation set, 51 failures among 1,500 rows)**

| Detector | ROC-AUC | PR-AUC | Recall @ FAR 5 % |
|:--|:--:|:--:|:--:|
| **One-Class SVM** | **0.9275** | **0.4013** | **0.6471** |
| Local Outlier Factor | 0.8988 | 0.3850 | 0.5294 |
| Gaussian Mixture Model | 0.8821 | 0.3698 | 0.5294 |
| Isolation Forest | 0.8079 | 0.1237 | 0.2745 |
| Autoencoder | 0.6803 | 0.1005 | 0.1961 |

**Final test performance (One-Class SVM, frozen threshold τ = −0.2489)**

| ROC-AUC | PR-AUC | Recall | Precision | False-alarm rate |
|:--:|:--:|:--:|:--:|:--:|
| 0.9384 | 0.4567 | 56.9 % (29/51) | 31.2 % | 4.42 % |

Power failures are detected best (92 % recall); tool-wear failures are hardest (25 %).

## Method

- **Dataset:** [AI4I 2020](https://archive.ics.uci.edu/dataset/601) (10,000 rows, 3.39 % failures, synthetic, CC BY 4.0).
- **Features (10):** 5 standardised numeric features, 2 engineered (temperature difference, power proxy), 3 one-hot `Type` columns. Failure-cause columns are never used as features.
- **Splits:** 6,763 normal rows for training; 1,500 for validation and 1,500 for test (both with 51 failures). `random_state=42`.
- **Metrics:** ROC-AUC, PR-AUC and recall under false-alarm constraints, since accuracy is misleading (≈ 96.6 % for "always normal").
- **Selected model:** One-Class SVM, RBF kernel, `nu=0.001`, `gamma=0.01`, scoring in under 1 ms per row.

## Repository Structure

```
Machine-Whisperer/
├── sprint1/              # Project definition, dataset audit, references
├── sprint2/              # EDA, pre-processing, evaluation protocol, processed data
├── sprint3/              # Detector training notebooks, tuning results, results_log.csv
│   ├── train_isolation_forest.ipynb   train_gmm.ipynb   train_autoencoder.ipynb
│   ├── train_lof.ipynb                train_ocsvm.ipynb
│   └── models/  scores/  figures/
├── sprint4/              # Model selection, threshold freezing, error analysis
├── sprint5/              # Final presentation, conclusion and limits
├── interface_integrated/ # Application and final models
├── Scores/               # Exported anomaly scores
├── ai4i2020.csv          # Dataset
├── requirements.txt
├── LICENSE
├── test_deployment.py
├── assets/               # README images (QR code, screenshots)
└── main_rapport.pdf      # Technical report
```

## Getting Started

```bash
git clone https://github.com/nailaben/Machine-Whisperer.git
cd Machine-Whisperer
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run <path-to-app-file>.py
```

The app runs at `http://localhost:8501`. To reproduce the experiments, run the notebooks in `sprint3/`; they share the same processed data and log to `results_log.csv`. The test set is only used to export scores, never for tuning.

## Limitations & Roadmap

- Synthetic data: results do not guarantee performance on a real machine.
- Only 51 validation failures, so small gaps between configurations are within noise.
- Random failures (RNF) cannot be detected from the parameters.
- **Next:** voice / vibration-based monitoring (NASA IMS Bearing dataset), feature-level explanations, database integration and live sensor monitoring.

## Team

ESI-SBA, École Nationale Supérieure d'Informatique de Sidi-Bel-Abbès, 2026–2027. Supervised by **Dr N. Dif**.

| Member | Role |
|:--|:--|
| Naila Benabdallah | Team leader: Isolation Forest, evaluation protocol, model selection |
| Iman Lebnagria | Data lead: datasets, EDA, One-Class SVM, GMM, error analysis |
| Liliana Amrani | Modeling lead: pre-processing, Autoencoder, model export |
| Wissal Zerour | Deployment lead: application, integration, explanations |
| Fatima Zahra Sekehal | Research lead: LOF, threshold and final evaluation, report |

## Acknowledgements

Dataset: Stephan Matzka, *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine Learning Repository, DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), licensed CC BY 4.0.

## License

The code is released under the [MIT License](./LICENSE). The AI4I 2020 dataset remains under CC BY 4.0.
