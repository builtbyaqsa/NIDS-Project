# ML-Based Intelligent Network Intrusion Detection & Risk Analysis System

An interactive, research-driven **Security Operations Center (SOC) Web Dashboard** and modular Python pipeline for network intrusion detection, unsupervised anomaly flagging, risk scoring (`0–100`), explainable AI (XAI) feature influence, SOC response recommendations, and SQLite telemetry logging.

---

## 1. Problem Statement & Research Gap
Conventional machine learning intrusion detection systems (IDS) often stop at binary or multi-class packet/flow classification without prioritizing alerts by operational risk, explaining why a flow was flagged, or separating known attack patterns from unusual/unseen traffic behavior.

This project addresses that gap by combining:
- **Supervised ML classification** for known traffic patterns
- **Unsupervised anomaly detection (`IsolationForest`)** for out-of-distribution / unusual flows
- **Tiered risk scoring (`Low`, `Medium`, `High`, `Critical`)** mapped to actionable SOC responses
- **Feature-level XAI contributions** for analyst interpretability
- **Persistent SQLite telemetry & exportable reports** for auditability

---

## 2. System Architecture & Pipeline
```text
Network Traffic / CSV Batch
        │
        ▼
Preprocessing & Feature Validation
        │
        ├──▶ Supervised ML Classifier ──▶ Attack Probability
        │
        └──▶ IsolationForest ─────────▶ Anomaly Flag & Score
                      │
                      ▼
             Risk Engine (0–100)
          (Low / Medium / High / Critical)
                      │
        ┌─────────────┴─────────────┐
        ▼                           ▼
  XAI Explainer           SOC Response Action
(Feature Influence)     (Monitor / Investigate /
        │                Escalate / Contain)
        └─────────────┬─────────────┘
                      ▼
       SQLite Telemetry & SOC Dashboard