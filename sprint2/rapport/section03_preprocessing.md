# Section 3: Preprocessing Decisions & Data Pipeline

**Report Section:** Section 3  
**Author:** Liliana (Modeling Lead) *(compiled verbatim from `sprint2/preprocessing.ipynb` and verified outputs in `sprint2/processed/`)*  
**Status:** Draft ready for Final Report assembly  

---

## 3.1 Anti-Leakage Splitting Strategy (`random_state = 42`)
To guarantee unbiased semi-supervised training and evaluation (`preprocessing.ipynb`, Cells 3–4):
1. **Stratified `70 / 15 / 15` Partition:**
   - First `train_test_split(..., train_size=0.70, stratify=df["Machine failure"], random_state=42)` creates `train_pool` (`7,000` rows) and `temp` (`3,000` rows).
   - Second `train_test_split(..., test_size=0.50, stratify=temp["Machine failure"], random_state=42)` splits `temp` into **Validation (`1,500` rows)** and **Test (`1,500` rows)**.
2. **Normal-Only Training Filtering:**
   - `train_df = train_pool[train_pool["Machine failure"] == 0].copy()` discards failures from training so models never observe faults during `fit()`.

| Split | Saved Files (`sprint2/processed/`) | Rows | Normal (`0`) | Failure (`1`) | Share of Failures |
|---|---|---:|---:|---:|---:|
| **Training** | `X_train.csv`, `y_train.csv`, `metadata_train.csv` | **6,763** | 6,763 | 0 | **0.00%** |
| **Validation** | `X_validation.csv`, `y_validation.csv`, `metadata_validation.csv` | **1,500** | 1,449 | 51 | **3.40%** |
| **Test** | `X_test.csv`, `y_test.csv`, `metadata_test.csv` | **1,500** | 1,449 | 51 | **3.40%** |

![Split Distribution](../../sprint2/figures/evaluation_split_distribution.png)
*Figure 1: Frozen 70/15/15 stratified data partition and validation failure-mode representation.*

## 3.2 Feature Selection, Engineering, Encoding & Scaling
- **Excluded Columns (Leakage & Identifier Prevention):**
  - Identifiers dropped from model matrix: `UDI`, `Product ID`.
  - Labels/causes extracted strictly to `y_*.csv` & `metadata_*.csv`: `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`.
- **Approved Engineered Features (`feature_recommendation.json` -> `KEEP`):**
  - `Temperature difference [K] = Process temperature [K] - Air temperature [K]`
  - `Power proxy = Torque [Nm] * Rotational speed [rpm]`
- **Categorical Encoding:** `OneHotEncoder(categories=[["L", "M", "H"]], handle_unknown="ignore", sparse_output=False)` fitted on normal `train_df[["Type"]]` → `Type_L`, `Type_M`, `Type_H`.
- **Standardization (`StandardScaler`):** Fitted **strictly on the 7 numerical columns of `train_df`** (zero leakage from validation/test), resulting in `10` total input features per observation:

| Numerical Feature | Fitted Train Mean ($\mu$) | Fitted Train Std ($\sigma$) |
|---|---:|---:|
| `Air temperature [K]` | 299.9821 | 1.9940 |
| `Process temperature [K]` | 309.9958 | 1.4837 |
| `Rotational speed [rpm]` | 1540.3621 | 167.3763 |
| `Torque [Nm]` | 39.6499 | 9.4844 |
| `Tool wear [min]` | 106.4131 | 63.1070 |
| `Temperature difference [K]` | 10.0137 | 0.9876 |
| `Power proxy` | 59665.2817 | 9667.0738 |

## 3.3 Integrity Verification Checks
All automated quality assertions passed in `preprocessing.ipynb` (Cells 16–20):
- Zero-overlap `UDI` ID sets across `train`, `validation`, and `test`.
- Exact index alignment across feature, label, and metadata exports; zero missing values; exact zero mean and unit std verified on scaled training features; CSV round-trip parity confirmed (`rtol=1e-9, atol=1e-9`).
- *(Action item noted for Sprint 4 deployment handoff: export the fitted `StandardScaler` + `OneHotEncoder` pipeline artifact alongside the selected final detector.)*
