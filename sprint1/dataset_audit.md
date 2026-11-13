# Dataset Audit – AI4I 2020 Predictive Maintenance

> All figures below were computed on `ai4i2020.csv` (522,048 bytes) in `main_notebook.ipynb`.

## 1. Source and licence

| Item | Value |
| --- | --- |
| Name | AI4I 2020 Predictive Maintenance Dataset |
| Author | Stephan Matzka (2020) |
| Repository | UCI Machine Learning Repository, dataset id 601 |
| DOI | 10.24432/C5HS5C |
| File | `ai4i2020.csv` (about 510 KB) |
| Donated | 29 Aug 2020 |
| Licence | CC BY 4.0 (free to share and adapt, with credit) |
| Nature | **Synthetic** data that imitates real industrial maintenance data |

## 2. Size and structure

- 10,000 rows (one row = one observation of a machine process).
- 14 columns.
- Missing values: 0 in every column.

## 3. Columns and types

| Column | Type | Role in Machine Whisperer |
| --- | --- | --- |
| UDI | int | Identifier, dropped |
| Product ID | text | Identifier, dropped |
| Type | categorical (L, M, H) | Feature, encoded |
| Air temperature [K] | float | Feature, scaled |
| Process temperature [K] | float | Feature, scaled |
| Rotational speed [rpm] | int | Feature, scaled |
| Torque [Nm] | float | Feature, scaled |
| Tool wear [min] | int | Feature, scaled |
| Machine failure | 0/1 | Label: select normal rows, evaluate, set threshold |
| TWF, HDF, PWF, OSF, RNF | 0/1 | Failure causes: never features (leakage); error analysis only |

How the features were generated (from the UCI description):

- Type: L = 60 %, M = 30 %, H = 10 % of products in the CSV.
- Air temperature: random walk, about 300 K, std 2 K.
- Process temperature: air temperature + 10 K, std 1 K.
- Torque: normal, mean 40 Nm, std 10 Nm.
- Tool wear: H/M/L add 5/3/2 min per use.

## 4. Failure rate and failure types

- Failure rate: 3.39 % (339 failures, 9,661 normal rows). Severe class imbalance: accuracy is misleading.
- Type distribution: L = 6,000, M = 2,997, H = 1,003. Failure rate by Type: L 3.92 % (235), M 2.77 % (83), H 2.09 % (21).
- Machine failure = 1 if at least one of five modes is true:

| Mode | Rule (UCI) |
| --- | --- |
| TWF | Tool replaced or fails at a random wear time between 200 and 240 min |
| HDF | Air–process temperature difference < 8.6 K and speed < 1380 rpm |
| PWF | Power (torque × speed) < 3500 W or > 9000 W |
| OSF | Tool wear × torque above 11,000 (L), 12,000 (M), 13,000 (H) minNm |
| RNF | 0.1 % random chance, independent of parameters |

- Counts per mode in the CSV: TWF = 46, HDF = 115, PWF = 95, OSF = 98, RNF = 19.
- Consequence: failures are defined by rules on the features. This is why TWF/HDF/PWF/OSF/RNF must not be used as features (leakage), and why RNF failures cannot be detected from parameters.

## 5. Duplicates and quality checks

- Duplicate rows: 0. UDI and Product ID are both unique.
- Label inconsistencies: 9 rows have Machine failure = 1 but no failure mode set; 18 rows have a failure mode set but Machine failure = 0. These 27 rows are label noise. They are kept as labelled.
- Value ranges:

| Feature | Min | Max | Mean | Std |
| --- | --- | --- | --- | --- |
| Air temperature [K] | 295.3 | 304.5 | 300.00 | 2.00 |
| Process temperature [K] | 305.7 | 313.8 | 310.01 | 1.48 |
| Rotational speed [rpm] | 1168 | 2886 | 1538.78 | 179.28 |
| Torque [Nm] | 3.8 | 76.6 | 39.99 | 9.97 |
| Tool wear [min] | 0 | 253 | 107.95 | 63.65 |

- Normal rows available for training: 9,661 (before the train/validation/test split).

## 6. Limitations

- One row per observation, **not** a vibration time series. UCI tags it "time-series", but there is no usable time ordering for this task.
- Synthetic: results demonstrate that the method works on this data, not on a real industrial machine.
- Most failures (HDF, PWF, OSF, TWF) are defined by rules on the features. RNF failures are random and cannot be detected from the parameters.

## 7. Second dataset (extension, not required)

| Dataset | Signal | Licence | Fit |
| --- | --- | --- | --- |
| NASA IMS Bearing | Vibration, run-to-failure, 2000 rpm | NASA public repository | Real vibration, but needs signal feature extraction (RMS, kurtosis, FFT) |
| MIMII | Machine sound (valves, pumps, fans, slide rails), normal vs anomalous | CC BY-SA 4.0 | Made for normal-only anomaly detection, but 100 GB and audio processing |
| MIMII DG (bearing) | Sound | CC BY-NC-SA 4.0 | Same, 4.4 GB for bearing |
| FEMTO-ST / PRONOSTIA | Vibration, temperature, run-to-failure | Not specified | Good, but prognosis-oriented |

**Decision:** AI4I 2020 is the only dataset used in this project. The candidates above provide raw vibration or sound signals, which require a separate signal feature-extraction pipeline and do not match the six tabular input parameters of this project. NASA IMS and MIMII are kept as possible future extensions.

## 8. Reference

Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications*. Third International Conference on Artificial Intelligence for Industries (AI4I 2020). Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
