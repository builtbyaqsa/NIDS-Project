# Model Evaluation & Experimentation Plan

## 1. Baseline & Model Comparison Matrix
### A. Benchmark Run (`data/processed/benchmark_traffic.csv` — `1,000` rows: `700` train, `300` test)

| Model | Accuracy | Precision | Recall | F1-Score | False Positive Rate | Inference Time | Confusion Matrix |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline (`tuned_model.pkl` / Random Forest) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 22.803 ms | `[TN=150, FP=0, FN=0, TP=150]` |
| Decision Tree | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.217 ms | `[TN=150, FP=0, FN=0, TP=150]` |
| Logistic Regression | 0.9867 | 1.0000 | 0.9733 | 0.9865 | 0.0000 | 0.817 ms | `[TN=150, FP=0, FN=4, TP=146]` |
| Gradient Boosting | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.829 ms | `[TN=150, FP=0, FN=0, TP=150]` |

### B. Initial Pilot Run (`data/raw/sample_traffic.csv` — `8` rows: `5` train, `3` test)
- All four models showed `0.3333` accuracy, `1.0000` recall, `0.5000` F1, and `1.0000` FPR due to tiny sample size (`3` test rows).

## 2. Error & Robustness Analysis
- **Sample Size Stabilization:** Moving from `8` pilot rows to `1,000` benchmark rows eliminated the `1.0000` FPR distortion seen on the tiny split.
- **Linear vs Non-Linear Boundary (`Logistic Regression`):** `Logistic Regression` achieved `0.817 ms` test inference time with `0` false positives (`FP=0`), but missed `4` attack flows (`FN=4`, recall `0.9733`), whereas `Random Forest`, `Decision Tree`, and `Gradient Boosting` achieved `1.0000` across precision, recall, and F1 on this benchmark split.
- **Dataset Separability & Next Step:** Because `benchmark_traffic.csv` uses synthetic normal vs. attack flow distributions, high scores on non-linear models reflect distinct feature separation; next, update `src/evaluate_anomaly.py` to accept `--csv` and evaluate cross-validation and `IsolationForest` on `1,000` rows.

## 3. Integrated Decision Pipeline (`app.py` + `src/`)
- **ML Detection & Classification:** `src/model_loader.py` (`data/processed/tuned_model.pkl`)
- **Risk Prioritization:** `src/risk_engine.py` (Risk score `0–100`, risk tier, recommended SOC response)
- **Explainable AI (XAI):** `src/xai_explainer.py` (Top contributing flow features)
- **SOC Telemetry & Audit:** `src/database.py` (`logs/nids_telemetry.db`), CSV export, and Markdown incident report