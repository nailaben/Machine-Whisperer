# Section 1: Introduction & Engineered-Feature Study

**Report Section:** Section 1  
**Author:** Fatima (Research Lead) *(compiled verbatim from `sprint2/feature_check.ipynb`, `sprint2/feature_recommendation.json`, and `sprint1/project_definition.md`)*  
**Status:** Draft ready for Final Report assembly  

---

## 1.1 Context: Predictive Maintenance & Anomaly Detection
Unplanned equipment breakdowns cause costly downtime, scrap, and safety hazards in industrial manufacturing. Predictive maintenance monitors process telemetry—temperature, rotational speed, mechanical torque, and cumulative tool wear—to flag abnormal operating regimes early so technicians can inspect machines before failure.

On the **AI4I 2020 Predictive Maintenance Dataset** (`10,000` observations), only **`339` observations (`3.39%`)** correspond to machine failure (`9,661` normal rows, `96.61%`). In real industrial environments, failures are similarly rare and diverse. Training standard supervised binary classifiers risks overfitting the scarce failure examples seen historically while missing novel degradation patterns.

To address this, **Machine Whisperer** formulates predictive maintenance as **semi-supervised anomaly detection**: detectors learn exclusively from **normal operating records (`Machine failure = 0`)** (`6,763` rows, `random_state = 42`), and deviations from that normal profile are scored on validation (`1,500` rows, `51` failures) and held-out test (`1,500` rows, `51` failures) splits.

## 1.2 Engineered-Feature Study (`sprint2/feature_check.ipynb`)
**Research Question:** Do physically motivated interaction features—**Temperature difference [K]** (`Process temperature [K] - Air temperature [K]`) and **Power proxy** (`Torque [Nm] * Rotational speed [rpm]`)—measurably improve failure detection over the 6 raw inputs alone (`5` numeric sensors + one-hot `Type`)?

**Experimental Setup (Leakage-Free):**
- Same `70 / 15 / 15` stratified split (`seed = 42`), keeping only normal rows in `X_train` (`6,763` rows) and evaluating strictly on `X_validation` (`1,500` rows, `51` failures); `X_test` untouched.
- `StandardScaler` and `OneHotEncoder(handle_unknown="ignore")` fitted strictly on `X_train`.
- Baseline feature matrix `Base`: shape `(6763, 8)` train, `(1500, 8)` val.
- Feature-engineered matrix `FE`: shape `(6763, 10)` train, `(1500, 10)` val.
- Detector tested: default `IsolationForest` evaluated on `seed = 42` and repeated across **5 seeds (`0..4`)**.

### Verified Validation Results

**Single-Seed Comparison (`random_state = 42`):**

| Feature Set | Shape (Train / Val) | ROC-AUC | PR-AUC | Recall (Default) |
|---|---|---:|---:|---:|
| `Base` (5 numeric + Type) | `(6763, 8)` / `(1500, 8)` | 0.728 | 0.069 | 0.647 |
| `FE` (+ Temp diff, Power) | `(6763, 10)` / `(1500, 10)` | **0.802** | **0.129** | **0.804** |

**Multi-Seed Stability Summary (`seeds 0..4`, Mean ± Std on Validation):**

| Feature Set | ROC-AUC | PR-AUC | Recall | Precision |
|---|---:|---:|---:|---:|
| `Base` | 0.722 ± 0.016 | 0.071 ± 0.007 | 0.667 ± 0.031 | 0.062 ± 0.004 |
| `FE` | **0.772 ± 0.017** | **0.096 ± 0.009** | **0.749 ± 0.026** | **0.072 ± 0.002** |

## 1.3 Engineering Decision (`feature_recommendation.json`)
- **Decision:** **`KEEP`** (`approved_for_pipeline = true`).
- **Justification:** Adding `Temperature difference [K]` and `Power` improved validation `ROC-AUC` by `+0.050` (`0.722` → `0.772`) and `Recall` by `+0.082` (`0.667` → `0.749`) across 5 seeds, consistently exceeding seed-to-seed variance, because thermal dissipation failures (`HDF`) and mechanical power failures (`PWF`) depend directly on these joint physical terms.

![Engineered Physical Quantities](../../sprint2/figures/raw_data_figures/07_engineered_quantities.png)
*Figure 1: Empirical separation of Temperature difference and Power between normal and failure cycles (`sprint2/figures/raw_data_figures/07_engineered_quantities.png`).*
