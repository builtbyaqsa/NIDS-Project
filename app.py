import importlib
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split

FEATURE_COLS = ["duration", "protocol_type", "service", "src_bytes", "dst_bytes"]
BENCHMARK_CSV = Path("data/processed/benchmark_traffic.csv")
SAMPLE_CSV = Path("data/raw/sample_traffic.csv")
MODEL_PKL = Path("data/processed/tuned_model.pkl")
DB_PATH = Path("logs/nids_telemetry.db")

PRESETS = {
    "Normal Web Flow": {
        "duration": 2,
        "protocol_type": 0,
        "service": 1,
        "src_bytes": 420,
        "dst_bytes": 1850,
    },
    "High-Volume Exfiltration": {
        "duration": 52,
        "protocol_type": 2,
        "service": 6,
        "src_bytes": 14200,
        "dst_bytes": 120,
    },
    "Suspicious Probe / Burst": {
        "duration": 14,
        "protocol_type": 1,
        "service": 5,
        "src_bytes": 6400,
        "dst_bytes": 450,
    },
}

st.set_page_config(
    page_title="NIDS SOC Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_soc_theme():
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0b1120;
            color: #f1f5f9;
        }
        [data-testid="stHeader"] {
            background-color: #0b1120 !important;
            border-bottom: 1px solid #1e293b;
        }
        [data-testid="stSidebar"] {
            background-color: #0f172a;
            border-right: 1px solid #1e293b;
        }
        [data-testid="stSidebar"] .stCaption,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label {
            color: #cbd5e1 !important;
        }
        .soc-header {
            background: linear-gradient(135deg, #0f172a 0%, #162544 100%);
            border: 1px solid #2b436e;
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 18px;
        }
        .soc-title {
            font-size: 1.42rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
        }
        .soc-sub {
            font-size: 0.9rem;
            color: #94a3b8;
            margin-top: 5px;
        }
        .soc-badge {
            display: inline-block;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            background-color: rgba(34, 197, 94, 0.16);
            color: #4ade80;
            border: 1px solid rgba(74, 222, 128, 0.45);
        }
        [data-testid="stMetric"] {
            background-color: #111b2e;
            border: 1px solid #243654;
            border-radius: 10px;
            padding: 14px 16px;
        }
        [data-testid="stMetricLabel"] {
            color: #94a3b8 !important;
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-weight: 700;
        }
        .soc-card {
            background-color: #111b2e;
            border: 1px solid #2b436e;
            border-left: 4px solid #38bdf8;
            border-radius: 10px;
            padding: 14px 16px;
            margin-top: 12px;
            margin-bottom: 12px;
            color: #e2e8f0;
        }
        .stButton > button {
            background-color: #0284c7;
            color: #ffffff;
            border: 1px solid #38bdf8;
            border-radius: 8px;
            font-weight: 600;
        }
        .stButton > button:hover {
            background-color: #0369a1;
            color: #ffffff;
        }
        .stButton > button:disabled {
            background-color: #1e293b !important;
            color: #94a3b8 !important;
            border-color: #334155 !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #111b2e !important;
            border: 1px dashed #3b5987 !important;
            color: #e2e8f0 !important;
        }
        .tier-critical { color: #f87171; font-weight: 700; }
        .tier-high { color: #fb923c; font-weight: 700; }
        .tier-medium { color: #facc15; font-weight: 700; }
        .tier-low { color: #4ade80; font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def try_import_module(module_name: str):
    try:
        return importlib.import_module(f"src.{module_name}")
    except Exception:
        return None


@st.cache_data
def load_csv_safely(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        return pd.DataFrame(columns=FEATURE_COLS + ["label"])
    df = pd.read_csv(path)
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


@st.cache_resource
def build_engine(csv_path_str: str):
    df = load_csv_safely(csv_path_str)
    model_loader_mod = try_import_module("model_loader")
    loaded_model = None

    if model_loader_mod is not None:
        for fn_name in ("load_model", "get_model", "load_tuned_model"):
            fn = getattr(model_loader_mod, fn_name, None)
            if callable(fn):
                try:
                    loaded_model = fn()
                    break
                except Exception:
                    pass

    if loaded_model is None and MODEL_PKL.exists():
        try:
            import joblib

            loaded_model = joblib.load(MODEL_PKL)
        except Exception:
            loaded_model = None

    if len(df) >= 20 and "label" in df.columns:
        y_raw = df["label"]
        if pd.api.types.is_numeric_dtype(y_raw):
            y = (pd.to_numeric(y_raw, errors="coerce").fillna(0) > 0).astype(int)
        else:
            y = (~y_raw.astype(str).str.lower().str.contains("normal")).astype(int)

        X = df[FEATURE_COLS]
        strat = y if y.value_counts().min() >= 2 else None
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=strat
        )
        rf_fallback = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_fallback.fit(X_train, y_train)

        iso = IsolationForest(contamination=0.25, random_state=42)
        iso.fit(X_train)
    else:
        rng = np.random.default_rng(42)
        X_syn = pd.DataFrame(
            {
                "duration": rng.integers(0, 60, 200),
                "protocol_type": rng.integers(0, 3, 200),
                "service": rng.integers(0, 8, 200),
                "src_bytes": rng.integers(50, 15000, 200),
                "dst_bytes": rng.integers(20, 4000, 200),
            }
        )
        y_syn = ((X_syn["src_bytes"] > 4500) | (X_syn["duration"] > 35)).astype(int)
        rf_fallback = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_syn, y_syn)
        iso = IsolationForest(contamination=0.25, random_state=42).fit(X_syn)

    active_clf = loaded_model if hasattr(loaded_model, "predict_proba") else rf_fallback
    return active_clf, rf_fallback, iso


def compute_risk_and_action(prob_attack: float, anomaly_flag: str):
    score = int(round(prob_attack * 85))
    if anomaly_flag == "Anomaly":
        score = min(100, score + 15)

    if score >= 80:
        return score, "Critical", "Isolate host / block source & escalate to SOC Tier-2"
    if score >= 55:
        return score, "High", "Rate-limit / inspect flow & alert SOC analyst"
    if score >= 30:
        return score, "Medium", "Monitor flow & log XAI top features for review"
    return score, "Low", "Allow traffic & record normal telemetry"


def compute_xai_factors(flow_df: pd.DataFrame, rf_model: RandomForestClassifier) -> pd.DataFrame:
    importances = getattr(
        rf_model, "feature_importances_", np.ones(len(FEATURE_COLS)) / len(FEATURE_COLS)
    )
    row_vals = flow_df[FEATURE_COLS].iloc[0].to_dict()
    medians = {
        "duration": 15.0,
        "protocol_type": 1.0,
        "service": 3.0,
        "src_bytes": 1500.0,
        "dst_bytes": 800.0,
    }

    rows = []
    for feat, imp in zip(FEATURE_COLS, importances):
        val = float(row_vals[feat])
        rel_shift = abs(val - medians[feat]) / max(medians[feat], 1.0)
        influence = round(float(imp * (1.0 + min(rel_shift, 3.0))), 4)
        rows.append({"feature": feat, "value": val, "influence_score": influence})

    return pd.DataFrame(rows).sort_values("influence_score", ascending=False).reset_index(drop=True)


def init_and_log_telemetry(record: dict):
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS soc_telemetry_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                source_mode TEXT,
                prediction TEXT,
                prob_attack REAL,
                anomaly_flag TEXT,
                anomaly_score REAL,
                risk_score INTEGER,
                risk_tier TEXT,
                soc_action TEXT,
                top_feature TEXT,
                latency_ms REAL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO soc_telemetry_events (
                timestamp, source_mode, prediction, prob_attack,
                anomaly_flag, anomaly_score, risk_score, risk_tier,
                soc_action, top_feature, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["timestamp"],
                record["source_mode"],
                record["prediction"],
                record["prob_attack"],
                record["anomaly_flag"],
                record["anomaly_score"],
                record["risk_score"],
                record["risk_tier"],
                record["soc_action"],
                record["top_feature"],
                record["latency_ms"],
            ),
        )
        conn.commit()


def fetch_telemetry_df(limit: int = 100) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(DB_PATH) as conn:
            tables = [
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            ]
            if "soc_telemetry_events" not in tables:
                return pd.DataFrame()
            return pd.read_sql_query(
                f"SELECT * FROM soc_telemetry_events ORDER BY id DESC LIMIT {int(limit)}", conn
            )
    except Exception:
        return pd.DataFrame()


def evaluate_single_flow(
    flow_dict: dict, active_clf, rf_fallback, iso, source_mode: str = "Single Flow"
):
    flow_df = (
        pd.DataFrame([flow_dict])[FEATURE_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    )
    t0 = time.perf_counter()
    if hasattr(active_clf, "predict_proba"):
        prob_attack = float(active_clf.predict_proba(flow_df)[0][1])
    else:
        prob_attack = float(active_clf.predict(flow_df)[0])
    latency_ms = round((time.perf_counter() - t0) * 1000, 3)

    iso_pred = int(iso.predict(flow_df)[0])
    anomaly_flag = "Anomaly" if iso_pred == -1 else "Normal"
    anomaly_score = round(float(iso.decision_function(flow_df)[0]), 4)

    prediction = "Attack" if prob_attack >= 0.5 else "Normal"
    risk_score, risk_tier, soc_action = compute_risk_and_action(prob_attack, anomaly_flag)
    xai_df = compute_xai_factors(flow_df, rf_fallback)
    top_feature = str(xai_df.iloc[0]["feature"]) if not xai_df.empty else "src_bytes"

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_mode": source_mode,
        "prediction": prediction,
        "prob_attack": round(prob_attack, 4),
        "anomaly_flag": anomaly_flag,
        "anomaly_score": anomaly_score,
        "risk_score": risk_score,
        "risk_tier": risk_tier,
        "soc_action": soc_action,
        "top_feature": top_feature,
        "latency_ms": latency_ms,
    }
    init_and_log_telemetry(record)
    return record, xai_df


def build_markdown_report(summary_df: pd.DataFrame, latest_record: dict | None) -> str:
    lines = [
        "# NIDS SOC Incident & Telemetry Report",
        f"- **Generated At:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Logged Events Shown:** {len(summary_df)}",
        "",
    ]
    if latest_record:
        lines.extend(
            [
                "## Latest Evaluated Flow",
                f"- **Prediction:** {latest_record['prediction']} (Attack Prob: {latest_record['prob_attack']})",
                f"- **Anomaly Status:** {latest_record['anomaly_flag']} (Score: {latest_record['anomaly_score']})",
                f"- **Risk Assessment:** {latest_record['risk_score']}/100 ({latest_record['risk_tier']})",
                f"- **Recommended SOC Action:** {latest_record['soc_action']}",
                f"- **Primary XAI Driver:** `{latest_record['top_feature']}`",
                "",
            ]
        )
    if not summary_df.empty:
        lines.append("## Recent Telemetry Snapshot (Top 15)")
        lines.append(summary_df.head(15).to_csv(index=False))
    return "\n".join(lines)


def main():
    inject_soc_theme()

    dataset_options = [
        p
        for p in ["data/processed/benchmark_traffic.csv", "data/raw/sample_traffic.csv"]
        if Path(p).exists()
    ]
    if not dataset_options:
        dataset_options = ["data/processed/benchmark_traffic.csv"]

    with st.sidebar:
        st.markdown("### ⚙️ SOC Control Panel")
        dataset_choice = st.selectbox("Reference / Batch Dataset", options=dataset_options, index=0)
        if hasattr(st, "toggle"):
            stream_active = st.toggle("Live Stream Mode", value=False)
        else:
            stream_active = st.checkbox("Live Stream Mode", value=False)
        stream_interval = st.slider(
            "Stream Step Delay (sec)", min_value=0.5, max_value=3.0, value=1.0, step=0.5
        )
        log_limit = st.selectbox("Telemetry Rows Loaded", options=[25, 50, 100, 250], index=2)
        st.markdown("---")
        st.caption("Pipeline: Traffic → ML → Anomaly → Risk (0–100) → XAI → SOC Action → SQLite")

    active_clf, rf_fallback, iso = build_engine(dataset_choice)

    status_label = "STREAMING ACTIVE" if stream_active else "ML ENGINE READY"
    header_html = (
        '<div class="soc-header">'
        '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">'
        "<div>"
        '<p class="soc-title">🛡️ Intelligent Network Intrusion Detection & Risk Analysis — SOC Dashboard</p>'
        '<p class="soc-sub">ML Classification • IsolationForest Anomaly Layer • Risk Scoring • XAI Explainability • SQLite Telemetry</p>'
        "</div>"
        f'<span class="soc-badge">● {status_label}</span>'
        "</div>"
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)

    telemetry_df = fetch_telemetry_df(limit=log_limit)
    total_events = len(telemetry_df)
    normal_events = int((telemetry_df["prediction"] == "Normal").sum()) if total_events else 0
    threat_events = (
        int((telemetry_df["risk_tier"].isin(["High", "Critical"])).sum()) if total_events else 0
    )
    anomaly_events = (
        int((telemetry_df["anomaly_flag"] == "Anomaly").sum()) if total_events else 0
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Telemetry Flows Logged", total_events)
    k2.metric("Normal Flows", normal_events)
    k3.metric("High / Critical Threats", threat_events)
    k4.metric("Anomaly Flags", anomaly_events)

    st.markdown("---")
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown("### 🎯 Single-Flow Packet Analyzer")
        preset_name = st.selectbox("Quick Traffic Preset", ["Custom"] + list(PRESETS.keys()))
        base_vals = PRESETS.get(
            preset_name,
            {
                "duration": 10,
                "protocol_type": 1,
                "service": 2,
                "src_bytes": 1200,
                "dst_bytes": 900,
            },
        )

        c1, c2, c3 = st.columns(3)
        duration = c1.number_input(
            "duration", min_value=0.0, value=float(base_vals["duration"]), step=1.0
        )
        protocol_type = c2.number_input(
            "protocol_type",
            min_value=0,
            max_value=10,
            value=int(base_vals["protocol_type"]),
            step=1,
        )
        service = c3.number_input(
            "service", min_value=0, max_value=20, value=int(base_vals["service"]), step=1
        )

        b1, b2 = st.columns(2)
        src_bytes = b1.number_input(
            "src_bytes", min_value=0.0, value=float(base_vals["src_bytes"]), step=100.0
        )
        dst_bytes = b2.number_input(
            "dst_bytes", min_value=0.0, value=float(base_vals["dst_bytes"]), step=100.0
        )

        if st.button("Analyze & Log Flow", type="primary"):
            rec, xai_df = evaluate_single_flow(
                {
                    "duration": duration,
                    "protocol_type": protocol_type,
                    "service": service,
                    "src_bytes": src_bytes,
                    "dst_bytes": dst_bytes,
                },
                active_clf,
                rf_fallback,
                iso,
                source_mode=f"Single ({preset_name})",
            )
            st.session_state["latest_record"] = rec
            st.session_state["latest_xai"] = xai_df
            telemetry_df = fetch_telemetry_df(limit=log_limit)

        latest_rec = st.session_state.get("latest_record")
        latest_xai = st.session_state.get("latest_xai")

        if latest_rec:
            tier_cls = f"tier-{str(latest_rec['risk_tier']).lower()}"
            line1 = (
                f"<b>Verdict:</b> {latest_rec['prediction']} &nbsp;|&nbsp; "
                f"<b>Attack Prob:</b> {latest_rec['prob_attack']} &nbsp;|&nbsp; "
                f"<b>Anomaly:</b> {latest_rec['anomaly_flag']} ({latest_rec['anomaly_score']})"
            )
            line2 = (
                f'<b>Risk Score:</b> <span class="{tier_cls}">'
                f"{latest_rec['risk_score']}/100 ({latest_rec['risk_tier']})</span> "
                f"&nbsp;|&nbsp; <b>Latency:</b> {latest_rec['latency_ms']} ms"
            )
            line3 = f"<b>Recommended SOC Action:</b> {latest_rec['soc_action']}"

            card_html = (
                '<div class="soc-card">'
                f"<div>{line1}</div>"
                f'<div style="margin-top:6px;">{line2}</div>'
                f'<div style="margin-top:6px;">{line3}</div>'
                "</div>"
            )
            st.markdown(card_html, unsafe_allow_html=True)

            if latest_xai is not None and not latest_xai.empty:
                st.markdown("**Explainable AI (XAI) — Top Feature Contributions**")
                st.bar_chart(latest_xai.set_index("feature")["influence_score"], height=180)

    with right_col:
        st.markdown("### 📦 Batch CSV Evaluation & SOC Charts")
        uploaded_file = st.file_uploader("Upload Traffic CSV (or use selected dataset)", type=["csv"])

        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            for col in FEATURE_COLS:
                if col not in batch_df.columns:
                    batch_df[col] = 0.0
                batch_df[col] = pd.to_numeric(batch_df[col], errors="coerce").fillna(0.0)
        else:
            batch_df = load_csv_safely(dataset_choice).head(100)

        if st.button("Run Batch Risk & Anomaly Scan") and not batch_df.empty:
            X_b = batch_df[FEATURE_COLS]
            probs_b = (
                active_clf.predict_proba(X_b)[:, 1]
                if hasattr(active_clf, "predict_proba")
                else active_clf.predict(X_b)
            )
            iso_b = iso.predict(X_b)
            rows_out = []
            for i in range(len(X_b)):
                anom_f = "Anomaly" if iso_b[i] == -1 else "Normal"
                sc, tr, act = compute_risk_and_action(float(probs_b[i]), anom_f)
                rows_out.append(
                    {
                        "flow_idx": i,
                        "prediction": "Attack" if probs_b[i] >= 0.5 else "Normal",
                        "prob_attack": round(float(probs_b[i]), 4),
                        "anomaly_flag": anom_f,
                        "risk_score": sc,
                        "risk_tier": tr,
                        "soc_action": act,
                    }
                )
            st.session_state["batch_res"] = pd.DataFrame(rows_out)

        batch_res = st.session_state.get("batch_res")
        if batch_res is not None and not batch_res.empty:
            st.dataframe(batch_res.head(20), height=210)
            st.markdown("**Risk Tier Distribution (Batch Scan)**")
            st.bar_chart(batch_res["risk_tier"].value_counts(), height=170)
        elif not telemetry_df.empty:
            st.markdown("**Risk Tier Distribution (SQLite Telemetry)**")
            st.bar_chart(telemetry_df["risk_tier"].value_counts(), height=190)
        else:
            st.info(
                "Single flow analyze karein ya batch scan chalayein taake risk distribution chart aur results dikhein."
            )

    st.markdown("---")
    st.markdown("### 📋 SQLite Telemetry Log & Incident Report Export")

    if not telemetry_df.empty:
        filter_tier = st.multiselect(
            "Filter by Risk Tier",
            options=["Low", "Medium", "High", "Critical"],
            default=["Low", "Medium", "High", "Critical"],
        )
        filtered_df = (
            telemetry_df[telemetry_df["risk_tier"].isin(filter_tier)]
            if filter_tier
            else telemetry_df
        )
        st.dataframe(filtered_df, height=240)

        exp1, exp2 = st.columns(2)
        exp1.download_button(
            "⬇️ Download Telemetry CSV",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="nids_telemetry_export.csv",
            mime="text/csv",
        )
        report_md = build_markdown_report(filtered_df, st.session_state.get("latest_record"))
        exp2.download_button(
            "⬇️ Download Incident Report (.md)",
            data=report_md.encode("utf-8"),
            file_name="nids_incident_report.md",
            mime="text/markdown",
        )
    else:
        st.caption(
            "Abhi SQLite telemetry log mein koi event nahi hai. Koi flow analyze karne par automatically yahan save ho jayega."
        )

    if stream_active:
        src_pool = load_csv_safely(dataset_choice)
        if not src_pool.empty:
            sample_row = src_pool[FEATURE_COLS].sample(1).iloc[0].to_dict()
            rec, xai_df = evaluate_single_flow(
                sample_row, active_clf, rf_fallback, iso, source_mode="Live Stream"
            )
            st.session_state["latest_record"] = rec
            st.session_state["latest_xai"] = xai_df
            time.sleep(stream_interval)
            st.rerun()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        st.error(f"Dashboard render error: {exc}")
        st.exception(exc)