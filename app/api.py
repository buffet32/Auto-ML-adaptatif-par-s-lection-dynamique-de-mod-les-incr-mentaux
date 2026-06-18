from fastapi import FastAPI, Response, HTTPException
from prometheus_client import Gauge, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, ConfigDict
from typing import Dict, Any, Optional

from app.streaming_engine import AdaptiveAutoMLEngine
from app.config import TRAIN_FILE, TEST_FILE, STREAM_DELAY
from app.data_loader import load_dataframe, dataframe_to_stream, split_features_target

import threading
import time
import os

app = FastAPI(title="Auto-ML Adaptatif API", version="1.0")

MODEL_CODE_MAPPING = {
    "hoeffding_tree": 1,
    "logreg_online": 2,
    "naive_bayes": 3,
    "knn": 4,
    "knn_adwin": 5,
    "sgd_classifier": 6,
}

engine = AdaptiveAutoMLEngine()
engine_lock = threading.Lock()

_stream_thread: threading.Thread | None = None
_stop_event = threading.Event()
_stream_status = {
    "running": False,
    "mode": "idle",
    "dataset": None,
    "n_instances": 0,
    "delay": STREAM_DELAY,
    "processed": 0,
    "started_at": None,
    "finished_at": None,
    "last_run_summary": None,
}

# ==================== Pydantic Models ====================

class PredictionRequest(BaseModel):
    """Requête de prédiction."""
    features: Dict[str, Any]
    
    class Config:
        json_schema_extra = {
            "example": {
                "features": {
                    "proto": 6,
                    "state": "ACC",
                    "dur": 0.5,
                    "sbytes": 1024,
                    "dbytes": 512,
                    "sttl": 64
                }
            }
        }


class PredictionResponse(BaseModel):
    """Réponse de prédiction."""
    model_config = ConfigDict(protected_namespaces=())

    prediction: int
    model_used: str
    confidence: float
    timestamp: float


class StreamStartRequest(BaseModel):
    n_instances: int = 1000
    delay: float = STREAM_DELAY
    dataset: str = "train"
    reset: bool = True


# ==================== Prometheus Metrics ====================

# Gauges = valeurs instantanées
global_accuracy_gauge = Gauge("auto_ml_global_accuracy", "Global accuracy of the Auto-ML engine")
rolling_accuracy_gauge = Gauge("auto_ml_rolling_accuracy", "Rolling accuracy of the Auto-ML engine")
global_kappa_gauge = Gauge("auto_ml_global_kappa", "Global Cohen's Kappa")
rolling_kappa_gauge = Gauge("auto_ml_rolling_kappa", "Rolling Cohen's Kappa")
avg_latency_gauge = Gauge("auto_ml_avg_latency_ms", "Average latency in milliseconds")
latency_gauge = Gauge("auto_ml_latency_ms", "Average latency in milliseconds")
cpu_gauge = Gauge("auto_ml_cpu_percent", "CPU usage percent")
ram_gauge = Gauge("auto_ml_ram_percent", "RAM usage percent")
cpu_usage_gauge = Gauge("auto_ml_cpu_usage", "CPU usage percent")
ram_usage_gauge = Gauge("auto_ml_ram_usage", "RAM usage percent")
instances_gauge = Gauge("auto_ml_current_instances", "Current run processed instances")
current_instance_gauge = Gauge("auto_ml_current_instance", "Current run processed instance index")
instances_total_gauge = Gauge("auto_ml_instances_total", "Current run processed instances")
model_switches_gauge = Gauge("auto_ml_current_model_switches", "Current run model switches")
drift_count_gauge = Gauge("auto_ml_current_drift_count", "Current run drift detections")
active_model_code_gauge = Gauge("auto_ml_active_model_code", "Current active model numeric code")
candidate_model_code_gauge = Gauge("auto_ml_candidate_model_code", "Last candidate model numeric code")
last_switch_instance_gauge = Gauge("auto_ml_last_switch_instance", "Last switch instance number")
switch_event_gauge = Gauge(
    "auto_ml_switch_event",
    "Model switch event marker; value is 1 for observed switch label sets",
    ["switch_instance", "old_model", "new_model", "reason"],
)
candidate_model_info = Gauge(
    "auto_ml_candidate_model_info",
    "Last candidate model proposed by the bandit",
    ["model_name"],
)

# Gauges nommées *_total pour représenter le total du run courant et permettre /stream/reset.
drift_total_gauge = Gauge("auto_ml_drift_count_total", "Current run drift detections")
switch_total_gauge = Gauge("auto_ml_model_switches_total", "Current run model switches")
seasonality_total_gauge = Gauge("auto_ml_seasonality_count_total", "Current run seasonality detections")

# Gauge texte indirect via labels
current_model_info = Gauge(
    "auto_ml_current_model_info",
    "Current active model",
    ["model_name"]
)

# Gauges par modèle pour panels Grafana
model_accuracy_gauge = Gauge(
    "auto_ml_model_accuracy",
    "Per-model online accuracy",
    ["model"]
)
model_rolling_accuracy_gauge = Gauge(
    "auto_ml_model_rolling_accuracy",
    "Per-model rolling accuracy",
    ["model"]
)
bandit_value_gauge = Gauge(
    "auto_ml_bandit_value",
    "Per-model bandit value estimate",
    ["model"]
)

_switch_event_labelsets: set[tuple[str, str, str, str]] = set()


def update_prometheus_metrics():
    """Met à jour toutes les métriques Prometheus."""
    with engine_lock:
        metrics = engine.metrics.to_dict()
        model_stats = engine.get_model_stats()
        bandit_values = dict(engine.bandit.values)
        candidate_model = engine.last_candidate_model
        model_names = list(engine.models.keys())

    # Gauges directs
    global_accuracy_gauge.set(metrics["global_accuracy"])
    rolling_accuracy_gauge.set(metrics["rolling_accuracy"])
    global_kappa_gauge.set(metrics["global_kappa"])
    rolling_kappa_gauge.set(metrics["rolling_kappa"])
    avg_latency_gauge.set(metrics["avg_latency_ms"])
    latency_gauge.set(metrics["avg_latency_ms"])
    cpu_gauge.set(metrics["cpu_percent"])
    ram_gauge.set(metrics["ram_percent"])
    cpu_usage_gauge.set(metrics["cpu_percent"])
    ram_usage_gauge.set(metrics["ram_percent"])
    instances_gauge.set(metrics["global_seen"])
    current_instance_gauge.set(metrics["global_seen"])
    instances_total_gauge.set(metrics["global_seen"])
    model_switches_gauge.set(metrics["model_switches"])
    drift_count_gauge.set(metrics["drift_count"])
    switch_total_gauge.set(metrics["model_switches"])
    drift_total_gauge.set(metrics["drift_count"])
    seasonality_total_gauge.set(metrics["seasonality_count"])

    current_model = metrics.get("current_model_name")
    active_model_code_gauge.set(MODEL_CODE_MAPPING.get(current_model, 0))
    candidate_model_code_gauge.set(MODEL_CODE_MAPPING.get(candidate_model, 0))
    last_switch_instance_gauge.set(metrics.get("last_switch_instance") or 0)

    if (
        metrics.get("last_switch_instance")
        and metrics.get("last_switch_old_model")
        and metrics.get("last_switch_new_model")
    ):
        reason = metrics.get("last_switch_event_reason") or metrics.get("last_switch_reason") or "unknown"
        short_reason = reason.split(":", 1)[0]
        labelset = (
            str(metrics["last_switch_instance"]),
            metrics["last_switch_old_model"],
            metrics["last_switch_new_model"],
            short_reason,
        )
        if labelset not in _switch_event_labelsets:
            _switch_event_labelsets.add(labelset)
        switch_event_gauge.labels(
            switch_instance=labelset[0],
            old_model=labelset[1],
            new_model=labelset[2],
            reason=labelset[3],
        ).set(1)

    # Remettre tous les labels de modèle à 0 puis activer le courant
    for model_name in model_names:
        current_model_info.labels(model_name=model_name).set(0)

    if current_model:
        current_model_info.labels(model_name=current_model).set(1)

    for model_name in model_names:
        candidate_model_info.labels(model_name=model_name).set(0)

    if candidate_model:
        candidate_model_info.labels(model_name=candidate_model).set(1)

    # Métriques par modèle attendues par Grafana
    for model_name, stats in model_stats.items():
        model_accuracy_gauge.labels(model=model_name).set(stats["accuracy"])
        model_rolling_accuracy_gauge.labels(model=model_name).set(stats["rolling_accuracy"])

    for model_name, value in bandit_values.items():
        bandit_value_gauge.labels(model=model_name).set(value)


def _dataset_file(dataset_name: str):
    dataset_name = dataset_name.lower()
    if dataset_name == "train":
        return TRAIN_FILE
    if dataset_name == "test":
        return TEST_FILE
    raise HTTPException(status_code=400, detail="dataset must be 'train' or 'test'")


def _streaming_loop(dataset_name: str, n_instances: int, delay: float):
    """
    Boucle de streaming dans le même process que l'API.
    Elle met à jour la même instance `engine` utilisée par /metrics et /metrics_json.
    """
    _stream_status.update(
        {
            "running": True,
            "mode": "background",
            "dataset": dataset_name,
            "n_instances": n_instances,
            "delay": delay,
            "processed": 0,
            "started_at": time.time(),
            "finished_at": None,
            "last_run_summary": None,
        }
    )

    try:
        df = load_dataframe(str(_dataset_file(dataset_name)))
    except Exception as e:
        print(f"[stream] failed to load dataset '{dataset_name}': {e}")
        _stream_status["running"] = False
        return

    switch_events = []
    last_result = None

    try:
        stream = dataframe_to_stream(df)
        previous_model = None
        for idx, (x, y) in enumerate(stream, start=1):
            if _stop_event.is_set() or idx > n_instances:
                break
            with engine_lock:
                result = engine.process_instance(x, y)
            _stream_status["processed"] = idx
            update_prometheus_metrics()

            chosen_model = result.get("chosen_model")
            if previous_model is not None and chosen_model != previous_model:
                switch_events.append(
                    {
                        "instance": idx,
                        "from_model": previous_model,
                        "to_model": chosen_model,
                        "reason": result.get("last_switch_reason"),
                        "accuracy": result["metrics"]["global_accuracy"],
                        "rolling_accuracy": result["metrics"]["rolling_accuracy"],
                        "candidate_model": result.get("candidate_model"),
                        "score_gain": result.get("score_gain"),
                        "switch_allowed": result.get("switch_allowed"),
                    }
                )

            previous_model = chosen_model
            last_result = result
            if delay and delay > 0:
                time.sleep(delay)
    finally:
        with engine_lock:
            final_metrics = engine.metrics.to_dict()
            model_stats = engine.get_model_stats()
            bandit_values = dict(engine.bandit.values)
            current_model = engine.current_model_name
            candidate_model = engine.last_candidate_model

        _stream_status["running"] = False
        _stream_status["finished_at"] = time.time()
        _stream_status["last_run_summary"] = {
            "dataset": dataset_name,
            "sample_size": _stream_status["processed"],
            "metrics": final_metrics,
            "model_stats": model_stats,
            "bandit_values": bandit_values,
            "current_model_name": current_model,
            "active_model": current_model,
            "candidate_model": candidate_model,
            "switch_events": switch_events,
            "last_result": last_result,
        }
        update_prometheus_metrics()


def _reset_engine():
    global engine
    with engine_lock:
        engine = AdaptiveAutoMLEngine()
    for labelset in _switch_event_labelsets:
        switch_event_gauge.labels(
            switch_instance=labelset[0],
            old_model=labelset[1],
            new_model=labelset[2],
            reason=labelset[3],
        ).set(0)
    _switch_event_labelsets.clear()
    _stream_status.update(
        {
            "running": False,
            "mode": "idle",
            "dataset": None,
            "n_instances": 0,
            "delay": STREAM_DELAY,
            "processed": 0,
            "started_at": None,
            "finished_at": None,
            "last_run_summary": None,
        }
    )
    for model_name in MODEL_CODE_MAPPING:
        current_model_info.labels(model_name=model_name).set(0)
        candidate_model_info.labels(model_name=model_name).set(0)
        model_accuracy_gauge.labels(model=model_name).set(0)
        model_rolling_accuracy_gauge.labels(model=model_name).set(0)
        bandit_value_gauge.labels(model=model_name).set(0)
    global_accuracy_gauge.set(0)
    rolling_accuracy_gauge.set(0)
    global_kappa_gauge.set(0)
    rolling_kappa_gauge.set(0)
    avg_latency_gauge.set(0)
    latency_gauge.set(0)
    instances_gauge.set(0)
    current_instance_gauge.set(0)
    instances_total_gauge.set(0)
    model_switches_gauge.set(0)
    switch_total_gauge.set(0)
    drift_count_gauge.set(0)
    drift_total_gauge.set(0)
    seasonality_total_gauge.set(0)
    active_model_code_gauge.set(0)
    candidate_model_code_gauge.set(0)
    last_switch_instance_gauge.set(0)
    update_prometheus_metrics()


def _stop_background_stream():
    global _stream_thread
    _stop_event.set()

    if _stream_thread is not None and _stream_thread.is_alive():
        _stream_thread.join(timeout=10)

    _stream_thread = None


def _start_background_stream(dataset_name: str = "train", n_instances: int = 1000, delay: float = STREAM_DELAY, reset: bool = True):
    global _stream_thread

    if _stream_thread is not None and _stream_thread.is_alive():
        return

    # Grafana/Prometheus must always observe a clean run from instance 0.
    _reset_engine()

    _stop_event.clear()
    _stream_thread = threading.Thread(
        target=_streaming_loop,
        args=(dataset_name, n_instances, delay),
        name="auto-ml-stream",
        daemon=True,
    )
    _stream_thread.start()


def _run_stream_once(dataset_name: str, sample_size: int, reset: bool, delay: float = 0.0):
    file_path = _dataset_file(dataset_name)
    _stop_background_stream()

    # Keep the query parameter for backward compatibility, but always reset
    # before a run so provisioned dashboards never mix two executions.
    _reset_engine()

    df = load_dataframe(str(file_path))
    X, y = split_features_target(df)

    sample_size = min(int(sample_size), len(X))
    if sample_size <= 0:
        raise HTTPException(status_code=400, detail="sample_size must be > 0")

    switch_events = []
    previous_model = None
    last_result = None

    _stream_status.update(
        {
            "running": True,
            "mode": "manual_run",
            "dataset": dataset_name,
            "n_instances": sample_size,
            "delay": delay,
            "processed": 0,
            "started_at": time.time(),
            "finished_at": None,
            "last_run_summary": None,
        }
    )

    try:
        for idx in range(sample_size):
            x_dict = X.iloc[idx].to_dict()
            y_true = int(y.iloc[idx])

            with engine_lock:
                result = engine.process_instance(x_dict, y_true)

            update_prometheus_metrics()
            _stream_status["processed"] = idx + 1

            chosen_model = result.get("chosen_model")
            if previous_model is not None and chosen_model != previous_model:
                switch_events.append(
                    {
                        "instance": idx + 1,
                        "from_model": previous_model,
                        "to_model": chosen_model,
                        "reason": result.get("last_switch_reason"),
                        "accuracy": result["metrics"]["global_accuracy"],
                        "rolling_accuracy": result["metrics"]["rolling_accuracy"],
                        "candidate_model": result.get("candidate_model"),
                        "score_gain": result.get("score_gain"),
                        "switch_allowed": result.get("switch_allowed"),
                    }
                )

            previous_model = chosen_model
            last_result = result
            if delay and delay > 0:
                time.sleep(delay)
    finally:
        _stream_status["running"] = False
        _stream_status["finished_at"] = time.time()

    with engine_lock:
        final_metrics = engine.metrics.to_dict()
        model_stats = engine.get_model_stats()
        bandit_values = dict(engine.bandit.values)
        current_model = engine.current_model_name
        candidate_model = engine.last_candidate_model

    summary = {
        "dataset": dataset_name,
        "sample_size": sample_size,
        "metrics": final_metrics,
        "model_stats": model_stats,
        "bandit_values": bandit_values,
        "current_model_name": current_model,
        "active_model": current_model,
        "candidate_model": candidate_model,
        "switch_events": switch_events,
        "last_result": last_result,
    }

    _stream_status["last_run_summary"] = summary
    update_prometheus_metrics()
    return summary


@app.on_event("startup")
def _start_streaming_background_task():
    if os.getenv("AUTO_ML_AUTOSTART", "false").lower() in {"1", "true", "yes"}:
        _start_background_stream()


@app.on_event("shutdown")
def _stop_streaming_background_task():
    _stop_background_stream()


# ==================== API Endpoints ====================

@app.get("/")
def root():
    """Racine de l'API."""
    return {
        "message": "Auto-ML Adaptatif API is running",
        "version": "1.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST)",
            "metrics": "/metrics (Prometheus)",
            "metrics_json": "/metrics_json"
        }
    }


@app.get("/health")
def health_check():
    """Vérification de santé de l'API."""
    with engine_lock:
        model_count = len(engine.models)
        instance_count = engine.metrics.global_seen
    
    return {
        "status": "healthy",
        "models_count": model_count,
        "instances_processed": instance_count
    }


@app.post("/stream/reset")
def reset_stream():
    """Réinitialise le moteur exposé par FastAPI, source unique des dashboards."""
    _stop_background_stream()
    _reset_engine()
    return {"status": "reset", "metrics": engine.metrics.to_dict()}


@app.post("/stream/start")
def start_stream(request: Optional[StreamStartRequest] = None):
    """Démarre un streaming ralenti dans le moteur FastAPI exposé à Prometheus."""
    request = request or StreamStartRequest()
    if request.n_instances <= 0:
        raise HTTPException(status_code=400, detail="n_instances must be > 0")
    if request.delay < 0:
        raise HTTPException(status_code=400, detail="delay must be >= 0")
    _start_background_stream(
        dataset_name=request.dataset,
        n_instances=request.n_instances,
        delay=request.delay,
        reset=request.reset,
    )
    return {"status": "started", "stream": dict(_stream_status)}


@app.post("/stream/stop")
def stop_stream():
    """Arrête le streaming continu de l'API."""
    _stop_background_stream()
    return {"status": "stopped", "stream": dict(_stream_status)}


@app.get("/stream/status")
def stream_status():
    """État du run streaming courant."""
    with engine_lock:
        metrics = engine.metrics.to_dict()
    return {
        "stream": dict(_stream_status),
        "metrics": metrics,
        "model_code_mapping": MODEL_CODE_MAPPING,
    }


@app.post("/stream/run")
def run_stream(dataset: str = "train", sample_size: int = 1000, reset: bool = True, delay: float = 0.0):
    """
    Exécute un run déterministe dans le moteur FastAPI.

    C'est l'endpoint à utiliser pour obtenir les mêmes métriques dans la console,
    Streamlit, Prometheus et Grafana.
    """
    return _run_stream_once(
        dataset_name=dataset,
        sample_size=sample_size,
        reset=reset,
        delay=delay,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Endpoint de prédiction avec le modèle actuel.
    
    Le modèle actuel est sélectionné automatiquement par le bandit multi-bras.
    
    Args:
        request: Dictionnaire des features
    
    Returns:
        Prédiction avec le modèle utilisé et la confiance
    """
    try:
        with engine_lock:
            prediction_payload = engine.predict_only(request.features)
        
        return PredictionResponse(
            prediction=prediction_payload["prediction"],
            model_used=prediction_payload["model_used"],
            confidence=prediction_payload["confidence"],
            timestamp=time.time()
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics_json")
def get_metrics_json():
    """Récupère toutes les métriques en JSON."""
    update_prometheus_metrics()
    with engine_lock:
        return {
            "global_metrics": engine.metrics.to_dict(),
            "model_stats": engine.get_model_stats(),
            "bandit_values": dict(engine.bandit.values),
            "current_model_name": engine.current_model_name,
            "active_model": engine.current_model_name,
            "candidate_model": engine.last_candidate_model,
            "active_model_code": MODEL_CODE_MAPPING.get(engine.current_model_name, 0),
            "candidate_model_code": MODEL_CODE_MAPPING.get(engine.last_candidate_model, 0),
            "model_code_mapping": MODEL_CODE_MAPPING,
            "cooldown_remaining": engine.cooldown_remaining,
            "stream": dict(_stream_status),
            "drift_detectors": {
                "adwin_drift_detected": engine.adwin_detector.drift_detected,
                "ph_drift_detected": engine.ph_detector.drift_detected,
            },
            "seasonality": {
                "detected": engine.seasonality_detector.seasonality_detected,
                "pattern_count": engine.seasonality_detector.pattern_count,
            }
        }


@app.get("/metrics")
def prometheus_metrics():
    """Endpoint Prometheus pour Grafana."""
    update_prometheus_metrics()
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
