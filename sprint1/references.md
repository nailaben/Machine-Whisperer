

# References

## A. Dataset

1. **AI4I 2020 Predictive Maintenance Dataset** – Matzka, S., 2020.

   Link: https://archive.ics.uci.edu/dataset/601

   **Why useful:** This is the dataset we use in our project. The page explains what each column means, for example air temperature, torque and tool wear. It also explains the five failure types (TWF, HDF, PWF, OSF and RNF) and how each one is defined. We use it to describe the data in the report and to decide which columns can be used as inputs.

## B. Anomaly detection methods

2. **Isolation Forest** – Liu, F. T., Ting, K. M., Zhou, Z.-H., 2008 (IEEE International Conference on Data Mining).

   Link: https://researchr.org/publication/LiuTZ08

   **Why useful:** This is the original paper for Isolation Forest, one of the models we train. The idea is that unusual data points are easier to separate from the rest, so they get a higher anomaly score. We use it to explain how the model works in the theory part of the report.

3. **LOF: Identifying Density-Based Local Outliers** – Breunig, M. M., Kriegel, H.-P., Ng, R. T., Sander, J., 2000 (ACM SIGMOD).

   Link: https://cs.fit.edu/~pkc/ml/related/breunig00sigmod.pdf

   **Why useful:** This is the original paper for Local Outlier Factor (LOF), one of the models we train. LOF compares how crowded the area around a point is with the area around its neighbors. A point in a much emptier area than its neighbors is flagged as unusual. We use it to explain LOF in the theory part of the report.

4. **Estimating the Support of a High-Dimensional Distribution** – Schölkopf, B., Platt, J. C., Shawe-Taylor, J., Smola, A. J., Williamson, R. C., 2001 (Neural Computation).

   Link: https://is.mpg.de/ei/publications/970

   **Why useful:** This is the original paper for One-Class SVM, one of the models we train. The model learns the shape of the normal data only and treats anything outside that shape as unusual. This matches our approach of training on normal machine readings. We use it to explain One-Class SVM in the theory part of the report.

## C. Explanation methods

5. **A Unified Approach to Interpreting Model Predictions** – Lundberg, S. M., Lee, S.-I., 2017 (NeurIPS).

   Link: https://arxiv.org/abs/1705.07874

   **Why useful:** This is the paper that introduced SHAP. SHAP shows how much each input column pushed a prediction up or down. Our app must show which machine parameters look most unusual, and SHAP is one way to do it for Isolation Forest. We use it to explain that part of the project in the report.