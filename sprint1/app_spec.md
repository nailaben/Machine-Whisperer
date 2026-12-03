# Application Specification – Machine Whisperer

**Author / Owner:** Wissal (Deployment Lead)  
**Sprint:** Sprint 1 – Topic, Datasets and Research  
**Source Prototype:** [`interface_integrated/interface_code/app.py`](../interface_integrated/interface_code/app.py)  

---

## 1. Purpose & Target Users
**Machine Whisperer** provides shop-floor operators and maintenance engineers with an interactive, interpretable anomaly-screening interface for rotating industrial equipment modeled on the AI4I 2020 telemetry schema. Rather than outputting an opaque score alone, the application produces a clear decision (`NORMAL` / `Inspect`), a calibrated anomaly score, and the top parameters deviating from normal operation.

## 2. Technology Stack
- **Web Framework:** Streamlit (`streamlit==1.67.0`) with wide layout (`st.set_page_config(page_title="Machine Whisperer", layout="wide")`).
- **UI Styling:** Custom stylesheet (`interface_integrated/interface_code/styling/style.css`), branded sidebar logo (`logo.png`), hero image (`picml.png`), and animated SVG ECG signal indicator.
- **Serving Runtime Dependencies:** `pandas==3.1.1`, `numpy==2.5.5`, `pillow==13.0.0`, `altair==6.3.0`, `uvicorn==0.54.0` (listed in `interface_integrated/interface_code/requirements.txt`).
- **Planned ML Backend (`Sprint 3 – Sprint 4`):** `predict.py` + `explain.py` loading the frozen final detector, fitted `StandardScaler` / `OneHotEncoder`, and frozen validation threshold $\tau^*$.

## 3. Input Specification
Users enter 6 raw operating parameters (five numeric sensor readings with multi-unit conversion + one categorical quality class):

| Input Parameter | Allowed Units (Base Unit First) | Typical Mean / Std (AI4I Normal Ref) | Role |
|---|---|---|---|
| `Type` | `L` (Low), `M` (Medium), `H` (High) | Default UI: `M` | One-hot encoded (`Type_L`, `Type_M`, `Type_H`) |
| `Air temperature` | `K`, `°C`, `°F` | `300.0 ± 2.0 K` | Base sensor + computes `Temperature difference [K]` |
| `Process temperature` | `K`, `°C`, `°F` | `310.0 ± 1.48 K` | Base sensor + computes `Temperature difference [K]` |
| `Rotational speed` | `rpm`, `rad/s`, `Hz` | `1540.0 ± 180.0 rpm` | Base sensor + computes `Power proxy` |
| `Torque` | `Nm`, `lbf·ft`, `kgf·m` | `40.0 ± 10.0 Nm` | Base sensor + computes `Power proxy` |
| `Tool wear` | `min`, `h`, `s` | `108.0 ± 63.3 min` | Base sensor |

*(Input completeness check rejects inspection if any of the 5 numeric sensor fields is empty.)*

## 4. Output Specification
After clicking **Run inspection**, the interface renders three coordinated result cards:
1. **Prediction Card:** Binary operational decision (`NORMAL` vs. `Inspect` / `ANOMALY` when `score >= threshold`) accompanied by an actionable technician prompt.
2. **Anomaly Score Card:** Continuous anomaly score visualized on a track bar (`calm` → `inspect` → `extreme`).
3. **Most Deviating Parameters Card (Explainability – Section 8.2):** Top 3 input features ranked by contribution/deviation magnitude (prototype uses $|z|$-deviation with $\pm 1.5\sigma$ `IN RANGE` / `OUT OF RANGE` indicators; final release pairs with model-specific attribution via **SHAP** [Lundberg & Lee, 2017], scaled-space perturbation, or reconstruction error).

## 5. Planned Modes & Future Scope
- **Measurements Mode (Active):** Structured sensor entry, unit conversion, reset controls, range badges, and anomaly diagnosis.
- **Voice Mode (Placeholder):** Reserved navigation tab (`"Voice inspection coming soon"`) for future acoustic predictive maintenance integration (e.g., MIMII).
