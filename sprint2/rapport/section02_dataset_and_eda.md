# Section 2: Dataset Description & Exploratory Data Analysis

**Report Section:** Section 2  
**Author:** Iman (Data Lead) *(compiled verbatim from `sprint1/dataset_audit.md`, `sprint2/feature_dictionary.csv`, and `sprint2/eda1.ipynb`)*  
**Status:** Draft ready for Final Report assembly  

---

## 2.1 AI4I 2020 Dataset Overview & Data Quality Audit
- **Source:** AI4I 2020 Predictive Maintenance Dataset (Matzka, 2020; UCI ID 601; DOI `10.24432/C5HS5C`; CC BY 4.0).
- **Dimensions & Completeness:** `10,000` observations (`9,661` normal, `339` failures = **`3.39%` failure rate**), `14` columns, **`0` missing values**, and **`0` duplicate rows**.
- **Product Quality Distribution (`Type`):** `L = 6,000` (`235` failures, `3.92%`), `M = 2,997` (`83` failures, `2.77%`), `H = 1,003` (`21` failures, `2.09%`).
- **Failure Modes (`373` mode flags across `339` failed rows; `24` rows have ≥2 modes):** `TWF = 46`, `HDF = 115`, `PWF = 95`, `OSF = 98`, `RNF = 19`.
- **Label Noise Identified:** `9` rows have `Machine failure = 1` with zero failure-mode flags, and `18` rows have a failure-mode flag while `Machine failure = 0` (`27` rows total, retained as labeled).
- **Leakage Policy:** `UDI`, `Product ID`, and `TWF`, `HDF`, `PWF`, `OSF`, `RNF` are strictly excluded from input features (cause flags reserved strictly for Sprint 4 error analysis).

![Failure Overview](../../sprint2/figures/raw_data_figures/01_failure_overview.png)
*Figure 1: Overall class imbalance (`9,661` vs. `339`), per-mode counts (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`), and failure rate by product Type (`L`, `M`, `H`).*

## 2.2 Descriptive Statistics (All `10,000` Observations)

| Feature | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Air temperature [K]` | 300.00 | 2.00 | 295.3 | 298.3 | 300.1 | 301.5 | 304.5 |
| `Process temperature [K]` | 310.01 | 1.48 | 305.7 | 308.8 | 310.1 | 311.1 | 313.8 |
| `Rotational speed [rpm]` | 1538.78 | 179.28 | 1168.0 | 1423.0 | 1503.0 | 1612.0 | 2886.0 |
| `Torque [Nm]` | 39.99 | 9.97 | 3.8 | 33.2 | 40.1 | 46.8 | 76.6 |
| `Tool wear [min]` | 107.95 | 63.65 | 0.0 | 53.0 | 108.0 | 162.0 | 253.0 |

![Distributions by Type](../../sprint2/figures/raw_data_figures/02_distributions_by_type.png)
*Figure 2: Feature density distributions stratified across product Types `L`, `M`, and `H`.*

## 2.3 Normal vs. Failure Operating Profiles
Comparing means across `Machine failure = 0` vs `1` and individual failure modes (`eda1.ipynb`):

| Profile | Air temp [K] | Process temp [K] | Rotational speed [rpm] | Torque [Nm] | Tool wear [min] |
|---|---:|---:|---:|---:|---:|
| **Normal (`y=0`)** | 299.97 (±1.99) | 310.00 (±1.49) | 1540.26 (±167.39) | 39.63 (±9.47) | 106.69 (±62.95) |
| **Failure (`y=1`)** | 300.89 (±2.07) | 310.29 (±1.36) | 1496.49 (±384.94) | **50.17 (±16.37)** | **143.78 (±72.76)** |
| `TWF` | 300.30 | 310.17 | 1566.17 | 37.84 | **216.37** |
| `HDF` | **302.56** | 310.79 | **1337.26** | 53.17 | 107.19 |
| `PWF` | 300.08 | 309.95 | **1763.97** | 48.51 | 101.88 |
| `OSF` | 300.04 | 310.07 | 1350.33 | **58.37** | **207.69** |
| `RNF` | 300.82 | 310.76 | 1485.00 | 43.67 | 124.47 |

![Normal vs Failure Boxplots](../../sprint2/figures/raw_data_figures/03_normal_vs_failure_boxplots.png)
*Figure 3: Normal vs. Failure boxplots highlighting elevated torque, wider rotational speed variance, and higher tool wear on failure rows.*

![Normal vs Failure Histograms](../../sprint2/figures/raw_data_figures/04_normal_vs_failure_histograms.png)
*Figure 4: Normalized feature histograms comparing normal vs. failure densities.*

## 2.4 Correlations, Coupled Relationships & Univariate IQR Analysis
- **Strong Linear Correlations:** `Air temperature [K]` vs `Process temperature [K]` = **`+0.876`**; `Torque [Nm]` vs `Rotational speed [rpm]` = **`-0.875`**.
- **Pairwise Linear Target Correlations:** `Torque [Nm]` (`+0.191`), `Tool wear [min]` (`+0.105`), `Air temperature [K]` (`+0.083`), `Rotational speed [rpm]` (`-0.044`), `Process temperature [K]` (`+0.036`).
- **IQR Outlier Signal:** `459` rows fall outside univariate `1.5 × IQR` bounds (`418` on `Rotational speed [rpm]`, `69` on `Torque [Nm]`), exhibiting a **`15.69%` failure rate** vs **`2.80%`** inside IQR bounds—confirming extreme operating points correlate strongly with failure, while joint thermal/power rules require multivariate & engineered features.

![Correlation Heatmap](../../sprint2/figures/raw_data_figures/05_correlation_heatmap.png)
*Figure 5: Pearson correlation matrix across raw numerical features and `Machine failure`.*

![Scatter Pairs](../../sprint2/figures/raw_data_figures/06_scatter_pairs.png)
*Figure 6: Bivariate scatter plots revealing failure clusters off the main thermal and torque–speed bands.*

![Engineered Quantities EDA](../../sprint2/figures/raw_data_figures/07_engineered_quantities.png)
*Figure 7: Failure separation along derived Temperature difference [K] and Power [W].*
