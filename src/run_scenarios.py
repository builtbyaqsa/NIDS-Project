import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split

from evaluate_models import FEATURE_COLS, load_or_build_dataset


def classify_risk_tier(prob_attack: float, anomaly_flag: str) -> tuple[int, str, str]:
    base_score = int(round(prob_attack * 85))
    if anomaly_flag == "Anomaly":
        base_score = min(100, base_score + 15)

    if base_score >= 80:
        return base_score, "Critical", "Isolate host / block source & escalate to SOC Tier-2"
    if base_score >= 55:
        return base_score, "High", "Rate-limit / inspect flow & alert SOC analyst"
    if base_score >= 30:
        return base_score, "Medium", "Monitor flow & log XAI top features for review"
    return base_score, "Low", "Allow traffic & record normal telemetry"


def run_controlled_scenarios(csv_path: str = "data/processed/benchmark_traffic.csv"):
    X, y = load_or_build_dataset(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    iso = IsolationForest(contamination=0.25, random_state=42)
    iso.fit(X_train)

    probs = clf.predict_proba(X_test)[:, 1]
    iso_preds = iso.predict(X_test)

    records = []
    for idx, (_, row) in enumerate(X_test.iterrows()):
        anom_flag = "Anomaly" if iso_preds[idx] == -1 else "Normal"
        score, tier, action = classify_risk_tier(float(probs[idx]), anom_flag)
        records.append(
            {
                "true_label": int(y_test.iloc[idx]),
                "prob_attack": round(float(probs[idx]), 4),
                "anomaly_flag": anom_flag,
                "risk_score": score,
                "risk_tier": tier,
                "soc_action": action,
            }
        )

    res_df = pd.DataFrame(records)

    print("\n=== Risk-Tier Distribution (Test Set: 300 flows) ===")
    tier_summary = (
        res_df.groupby(["risk_tier", "soc_action"])
        .agg(count=("risk_score", "count"), avg_score=("risk_score", "mean"))
        .reset_index()
    )
    tier_summary["avg_score"] = tier_summary["avg_score"].round(1)
    print(tier_summary.to_string(index=False))

    # Scenario checks S1 - S5
    s1 = res_df[(res_df["true_label"] == 0) & (res_df["anomaly_flag"] == "Normal")].head(1)
    s2 = res_df[(res_df["true_label"] == 1) & (res_df["anomaly_flag"] == "Normal")].head(1)
    s4_count = int((res_df["risk_tier"].isin(["High", "Critical"])).sum())
    s5 = res_df[res_df["anomaly_flag"] == "Anomaly"].sort_values("risk_score", ascending=False).head(1)

    print("\n=== Controlled Scenarios Snapshot (S1-S5) ===")
    print(f"S1 (Normal Traffic):   risk_tier={s1['risk_tier'].values[0]}, score={s1['risk_score'].values[0]}")
    print(f"S2 (Known Attack):     risk_tier={s2['risk_tier'].values[0]}, score={s2['risk_score'].values[0]}")
    print(f"S3 (Batch Mix):        total_evaluated={len(res_df)} rows")
    print(f"S4 (High/Crit Burst):  high_or_critical_flows={s4_count}/{len(res_df)}")
    print(f"S5 (Novel/Anomalous):  risk_tier={s5['risk_tier'].values[0]}, score={s5['risk_score'].values[0]}")


if __name__ == "__main__":
    run_controlled_scenarios()