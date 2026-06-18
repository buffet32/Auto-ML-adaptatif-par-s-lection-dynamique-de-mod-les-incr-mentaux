import pandas as pd

from app.bandit import create_bandit
from app.config import (
    MIN_MODEL_EVALS_BEFORE_SWITCH,
    MIN_SAMPLES_BEFORE_SWITCH,
)
from app.data_loader import split_features_target
from app.models import KNNADWINWrapper, SGDClassifierWrapper, build_base_models
from app.streaming_engine import AdaptiveAutoMLEngine


def _sample_features():
    return {
        "proto": "tcp",
        "state": "ACC",
        "dur": 1.0,
        "sbytes": 1024,
        "dbytes": 512,
        "sttl": 64,
    }


def _feed_shadow_results(engine, active_correct, candidate_correct):
    active = "hoeffding_tree"
    candidate = "knn"

    for _ in range(MIN_MODEL_EVALS_BEFORE_SWITCH):
        engine.metrics.update_model_result(active, active_correct)
        engine.metrics.update_model_result(candidate, candidate_correct)
        engine.model_scores[active]["seen"] += 1
        engine.model_scores[active]["correct"] += active_correct
        engine.model_scores[candidate]["seen"] += 1
        engine.model_scores[candidate]["correct"] += candidate_correct

    for name in engine.models:
        engine.bandit.counts[name] = MIN_MODEL_EVALS_BEFORE_SWITCH
        engine.bandit.values[name] = 0.1

    engine.bandit.values[candidate] = 0.9
    engine.bandit.total_counts = MIN_MODEL_EVALS_BEFORE_SWITCH * len(engine.models)


def test_sgd_wrapper_learns_numeric_features():
    model = SGDClassifierWrapper()
    x = _sample_features()

    assert model.predict_one(x) == 0

    model.learn_one(x, 1)
    prediction = model.predict_one(x)

    assert prediction in {0, 1}


def test_knn_adwin_wrapper_predicts_and_learns():
    model = KNNADWINWrapper(n_neighbors=3, delta=0.01)
    x = _sample_features()

    assert model.predict_one(x) == 0

    model.learn_one(x, 1)

    assert model.predict_one(x) in {0, 1}
    assert model.drift_count >= 0


def test_build_base_models_exposes_plain_knn_and_knn_adwin():
    models = build_base_models()

    assert "knn" in models
    assert "knn_adwin" in models
    assert isinstance(models["knn_adwin"], KNNADWINWrapper)


def test_ucb1_bandit_prefers_higher_float_reward():
    bandit = create_bandit("ucb1", arms=["a", "b"])
    bandit.update("a", 0.9)
    bandit.update("b", 0.2)

    assert bandit.best_arm() == "a"
    assert bandit.values["a"] > bandit.values["b"]


def test_engine_initialization_has_shadow_models_and_metrics():
    engine = AdaptiveAutoMLEngine()

    assert engine.current_model_name is None
    assert set(engine.models) == set(engine.bandit.arms)
    assert engine.metrics.global_seen == 0
    assert engine.get_model_stats().keys() == engine.models.keys()


def test_predict_only_returns_active_or_best_model_prediction():
    engine = AdaptiveAutoMLEngine()
    prediction = engine.predict_only(_sample_features())

    assert prediction["prediction"] in {0, 1}
    assert prediction["model_used"] in engine.models
    assert set(prediction["predictions"]) == set(engine.models)
    assert 0.0 <= prediction["confidence"] <= 1.0


def test_process_instance_updates_metrics_and_shadow_bandit():
    engine = AdaptiveAutoMLEngine()
    result = engine.process_instance(_sample_features(), 0)

    assert result["correct"] in {0, 1}
    assert engine.metrics.global_seen == 1
    assert engine.metrics.global_correct >= 0
    assert engine.current_model_name in engine.models

    for model_name in engine.models:
        assert engine.model_scores[model_name]["seen"] == 1
        assert engine.bandit.counts[model_name] == 1


def test_no_drift_on_short_stable_stream():
    engine = AdaptiveAutoMLEngine()

    for _ in range(30):
        result = engine.process_instance(_sample_features(), 0)

    assert result["drift_detected"] is False
    assert engine.metrics.drift_count == 0


def test_stability_filter_blocks_unreliable_candidate(monkeypatch):
    engine = AdaptiveAutoMLEngine()
    engine.current_model_name = "hoeffding_tree"
    engine.metrics.current_model_name = "hoeffding_tree"
    engine.instance_count = MIN_SAMPLES_BEFORE_SWITCH
    engine.cooldown_remaining = 0

    for _ in range(MIN_MODEL_EVALS_BEFORE_SWITCH):
        engine.metrics.update_model_result("hoeffding_tree", 1)

    for _ in range(MIN_MODEL_EVALS_BEFORE_SWITCH - 1):
        engine.metrics.update_model_result("knn", 1)

    for name in engine.models:
        engine.bandit.counts[name] = MIN_MODEL_EVALS_BEFORE_SWITCH
        engine.bandit.values[name] = 0.1

    monkeypatch.setattr(engine.bandit, "select_arm", lambda: "knn")

    selected = engine._select_model_with_bandit()

    assert selected == "hoeffding_tree"
    assert engine.current_model_name == "hoeffding_tree"
    assert engine.last_switch_allowed is False
    assert "candidate_reliable=False" in engine.last_switch_reason


def test_stability_filter_allows_better_reliable_candidate(monkeypatch):
    engine = AdaptiveAutoMLEngine()
    engine.current_model_name = "hoeffding_tree"
    engine.metrics.current_model_name = "hoeffding_tree"
    engine.instance_count = MIN_SAMPLES_BEFORE_SWITCH
    engine.cooldown_remaining = 0

    _feed_shadow_results(engine, active_correct=0, candidate_correct=1)
    monkeypatch.setattr(engine.bandit, "select_arm", lambda: "knn")

    selected = engine._select_model_with_bandit()

    assert selected == "knn"
    assert engine.current_model_name == "knn"
    assert engine.metrics.model_switches == 1
    assert engine.last_switch_allowed is True
    assert engine.last_score_gain >= 0.02


def test_data_loader_drops_target_and_metadata_columns():
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "attack_cat": ["DoS", "Normal"],
            "label": [0, 1],
            "feature_a": [10, 20],
        }
    )

    X, y = split_features_target(df)

    assert list(X.columns) == ["feature_a"]
    assert y.tolist() == [0, 1]


def test_fastapi_core_endpoints():
    from app.api import PredictionRequest, health_check, predict, root

    root_response = root()
    health_response = health_check()
    predict_response = predict(PredictionRequest(features=_sample_features()))

    assert root_response["version"] == "1.0"
    assert health_response["status"] == "healthy"
    assert predict_response.prediction in {0, 1}
    assert predict_response.model_used
