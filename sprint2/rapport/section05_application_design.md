# Section 5: Application Design – Machine Whisperer

**Report Section:** Section 5  
**Author:** Wissal (Deployment Lead) *(compiled verbatim from `interface_integrated/interface_code/app.py`, `requirements.txt`, and `sprint1/app_spec.md`)*  
**Status:** Draft ready for Final Report assembly  

---

## 5.1 System Architecture & User Interface Stack
The **Machine Whisperer** web application (`interface_integrated/interface_code/app.py`) is built using **Streamlit (`1.67.0`)** in a responsive wide layout paired with custom styling (`styling/style.css`), branded graphics (`logo.png`, `picml.png`), and a custom animated SVG status waveform (`ecg()`).

Sidebar navigation separates the interface into two operational views:
- **`Measurements` Mode (Active):** Interactive sensor entry grid with unit conversions, range validation badges, anomaly score meter, and top deviating parameter breakdown.
- **`Voice` Mode (Planned Extension):** Reserved view (`"Voice inspection coming soon"`) designed for future machine-audio anomaly integration.

## 5.2 Multi-Unit Inputs & State Management
The interface mirrors the exact 6 raw operating inputs defined in Sprint 1–2 (`FEATURES` dictionary in `app.py`) and converts all user-entered units cleanly into canonical dataset units before evaluation:

| Field Key | Display Label | Supported Units (Conversion Base First) | Reference Normal Mean / Std | Typical Range (`±1.5σ`) |
|---|---|---|---|---|
| `ptype` | `Type` | `L` (Low), `M` (Medium), `H` (High) | Default `M` | Categorical |
| `air` | `Air temperature` | `K`, `°C`, `°F` | `300.0 ± 2.0 K` | `[297.0, 303.0] K` |
| `process` | `Process temperature` | `K`, `°C`, `°F` | `310.0 ± 1.48 K` | `[307.78, 312.22] K` |
| `rpm` | `Rotational speed` | `rpm`, `rad/s`, `Hz` | `1540.0 ± 180.0 rpm` | `[1270.0, 1810.0] rpm` |
| `torque` | `Torque` | `Nm`, `lbf·ft`, `kgf·m` | `40.0 ± 10.0 Nm` | `[25.0, 55.0] Nm` |
| `wear` | `Tool wear` | `min`, `h`, `s` | `108.0 ± 63.3 min` | `[13.05, 202.95] min` |

When **Run inspection** is pressed, `run_inspection()` verifies completeness (`"Fill in all five readings first."` if any field is unset) and updates `IN RANGE` / `OUT OF RANGE` card badges (`RANGE_SIGMA = 1.5`).

## 5.3 Output Cards & Integration Interface for Final ML Pipeline
`results()` displays three visual diagnostic panels:
1. **Prediction Card:** Binary decision (`NORMAL` when `score < ANOMALY_THRESHOLD` (`0.5`), else `ANOMALY` / inspect prompt).
2. **Anomaly Score Card:** Continuous gauge (`0.00`–`1.00`) plotted on a horizontal scale (`0 · calm` → `0.50 · inspect` → `1 · extreme`).
3. **Most Deviating Parameters Card:** Ranks the top 3 sensors by deviation magnitude (`z`-score progress bars scaled up to `3σ`, indicating whether each reading sits above or below typical operation).

**Prototype Status & Sprint 4 Integration Plan:** Currently `anomaly_score(z_scores, ptype)` computes a placeholder score $1 - \exp(-\overline{z^2}/3)$ so the end-to-end UI operates independently during development. In Sprint 4 integration, this function will be replaced by `predict.py` and `explain.py`, loading the serialized final model, Liliana's fitted `StandardScaler` / `OneHotEncoder`, the frozen validation threshold $\tau^*$, and Section 8.2 per-feature explanation attributions.
