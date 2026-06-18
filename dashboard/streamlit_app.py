import streamlit as st
import requests
import pandas as pd
import time
import os

API_URL = os.getenv("AUTO_ML_API_URL", "http://localhost:8000/metrics_json")

st.set_page_config(page_title="Dashboard - Auto-ML Adaptatif", layout="wide")
st.title("Dashboard - Auto-ML Adaptatif")

placeholder = st.empty()
history = []

while True:
    try:
        response = requests.get(API_URL, timeout=5)
        response.raise_for_status()
        data = response.json()

        metrics = data["global_metrics"]
        model_stats = data["model_stats"]
        bandit_values = data["bandit_values"]
        active_model = data.get("active_model") or data.get("current_model_name")
        candidate_model = data.get("candidate_model")
        cooldown_remaining = data.get("cooldown_remaining")
        stream_status = data.get("stream", {})

        history.append({
            "global_seen": metrics["global_seen"],
            "global_accuracy": metrics["global_accuracy"],
            "rolling_accuracy": metrics["rolling_accuracy"],
            "global_kappa": metrics.get("global_kappa", 0.0),
            "rolling_kappa": metrics.get("rolling_kappa", 0.0),
            "avg_latency_ms": metrics["avg_latency_ms"],
            "cpu_percent": metrics["cpu_percent"],
            "ram_percent": metrics["ram_percent"],
            "drift_count": metrics["drift_count"],
            "model_switches": metrics["model_switches"],
        })

        df_hist = pd.DataFrame(history)

        with placeholder.container():
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Instances", metrics["global_seen"])
            c2.metric("Accuracy globale", f"{metrics['global_accuracy']:.4f}")
            c3.metric("Drifts", metrics["drift_count"])
            c4.metric("Switches", metrics["model_switches"])

            c5, c6, c7, c8 = st.columns(4)
            c5.metric("Rolling accuracy", f"{metrics['rolling_accuracy']:.4f}")
            c6.metric("Modèle actif", active_model or "n/a")
            c7.metric("Candidat bandit", candidate_model or "n/a")
            c8.metric("Latence moyenne", f"{metrics['avg_latency_ms']:.2f} ms")

            st.caption(
                f"Source: FastAPI /metrics_json | "
                f"Mode: {stream_status.get('mode', 'n/a')} | "
                f"Dataset: {stream_status.get('dataset', 'n/a')} | "
                f"Cooldown restant: {cooldown_remaining}"
            )

            st.subheader("Évolution des métriques")
            if not df_hist.empty:
                st.line_chart(df_hist[["global_accuracy", "rolling_accuracy", "global_kappa", "rolling_kappa"]])
                st.line_chart(df_hist[["avg_latency_ms"]])
                st.line_chart(df_hist[["cpu_percent", "ram_percent"]])

            st.subheader("Statistiques par modèle")
            model_df = pd.DataFrame(model_stats).T
            st.dataframe(model_df, use_container_width=True)

            st.subheader("Valeurs du bandit")
            bandit_df = pd.DataFrame(
                [{"model": k, "estimated_value": v} for k, v in bandit_values.items()]
            )
            st.dataframe(bandit_df, use_container_width=True)

        time.sleep(2)

    except Exception as e:
        st.error(f"Erreur connexion API: {e}")
        time.sleep(2)
