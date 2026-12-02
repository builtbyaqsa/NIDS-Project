# Controlled Scenarios & Research Results Template

## 1. Controlled Evaluation Scenarios
| Scenario ID | Scenario Name | Input Source | Observed / Expected Behavior | Logged / Evaluated Output |
| :--- | :--- | :--- | :--- | :--- |
| S1 | Normal Traffic | Benchmark Test Split (`300` flows) | Low risk, Normal class | `Low` tier, score `0` (sample normal flow) |
| S2 | Known Attack | Benchmark Test Split (`300` flows) | Elevated risk, Attack class | `Critical` tier, score `84` (sample known attack flow) |
| S3 | Batch Traffic Mix | `data/processed/benchmark_traffic.csv` | Per-row predictions & risk scoring | `300` test rows evaluated (`150` Low, `3` High, `147` Critical) |
| S4 | High/Crit Burst | Benchmark Test Split (`300` flows) | High/Critical threat surge detection | `150/300` flows classified as `High` or `Critical` |
| S5 | Unusual / Novel Flow | Anomaly-flagged flows (`IsolationForest`) | Risk + Anomaly inspection | `Critical` tier, score `100` (top anomalous flow) |

## 2. Cross-Validation & Anomaly Detection Observations (`src/evaluate_anomaly.py`)
### A. Benchmark Run (`data/processed/benchmark_traffic.csv` — `1,000` rows)
- **5-Fold Stratified Cross-Validation (Random Forest):** Fold accuracies `[1.0, 1.0, 1.0, 1.0, 1.0]` with mean `1.0000` and standard deviation `0.0000` across `500` Normal and `500` Attack samples, confirming stable performance on the benchmark dataset.
- **Isolation Forest Anomaly Layer (`contamination=0.25`):** Flagged `250` total flows (`225` Attack vs. `25` Normal) and marked `750` flows as normal (`275` Attack vs. `475` Normal), showing that `contamination=0.25` isolates the top `25%` most extreme/outlier flows rather than every attack flow.
- **Extreme Outlier Characteristics:** Top anomalous flows (scores down to `-0.0823`) combined high `src_bytes` (up to `14,905`) with `protocol_type=2` or elevated `duration`/`service` values.

### B. Initial Pilot Run (`data/raw/sample_traffic.csv` — `8` rows)
- **4-Fold Stratified Cross-Validation (Random Forest):** Fold accuracies `[1.0, 0.5, 0.5, 0.5]` with mean `0.6250` (`2` validation rows per fold), highlighting high variance on small datasets.
- **Isolation Forest Anomaly Layer:** Flagged rows `3` (`src_bytes=7800, dst_bytes=50`, score `-0.0129`) and `4` (`duration=15, dst_bytes=1200`, score `-0.0608`) as anomalies while marking higher-normality rows (`0, 2, 5, 6, 7`) as normal (`0.0043` to `0.0894`).

## 3. Summary Tables & Figures Checklist
- **Table 1:** Model comparison (`tuned_model.pkl` baseline vs candidate models — recorded in `docs/model_evaluation_plan.md`)
- **Table 2 — Risk-Tier Distribution (`300` Benchmark Test Flows):**
  - **Low:** `150` flows (`avg_score: 1.3`) — `Allow traffic & record normal telemetry`
  - **Medium:** `0` flows on current benchmark test split — `Monitor flow & log XAI top features for review`
  - **High:** `3` flows (`avg_score: 74.7`) — `Rate-limit / inspect flow & alert SOC analyst`
  - **Critical:** `147` flows (`avg_score: 93.0`) — `Isolate host / block source & escalate to SOC Tier-2`
- **Table 3:** Known vs anomalous traffic observations (`IsolationForest` scores + `S1–S5` scenarios recorded above)
- **Figures:** Confusion matrix, attack/risk distributions, XAI factor view, system architecture, and Streamlit dashboard screenshots