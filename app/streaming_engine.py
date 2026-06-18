import logging
import time

from river import drift

from app.bandit import create_bandit
from app.metrics_store import MetricsStore
from app.models import build_base_models, clone_models
from app.config import (
    EPSILON,
    ROLLING_WINDOW_SIZE,
    DRIFT_RESET_ENABLED,
    ADWIN_DELTA,
    PH_THRESHOLD,
    PH_DELTA,
    PH_RESET_ENABLED,
    SEASONALITY_WINDOW,
    SEASONALITY_ENABLED,
    SEASONALITY_VARIANCE_RATIO,
    BANDIT_TYPE,
    UCB1_C,
    SWITCH_COOLDOWN,
    LATENCY_PENALTY_WEIGHT,
    SWITCH_MARGIN,
    CONFIDENCE_THRESHOLD,
    ACTIVE_DEGRADATION_THRESHOLD,
    MIN_SAMPLES_BEFORE_SWITCH,
    MIN_MODEL_EVALS_BEFORE_SWITCH,
)

logger = logging.getLogger(__name__)


class PageHinkleyDriftDetector:
    def __init__(self, threshold=5.0, delta=0.001):
        self.threshold = threshold
        self.delta = delta
        self.reset()

    def update(self, error):
        error = float(error)
        self.n += 1
        self.mean += (error - self.mean) / self.n
        self.cumulative_sum += error - self.mean - self.delta
        self.min_cumulative_sum = min(self.min_cumulative_sum, self.cumulative_sum)
        self.drift_detected = (self.cumulative_sum - self.min_cumulative_sum) > self.threshold
        return self.drift_detected

    def reset(self):
        self.mean = 0.0
        self.cumulative_sum = 0.0
        self.min_cumulative_sum = 0.0
        self.n = 0
        self.drift_detected = False


class SeasonalityDetector:
    def __init__(self, window_size=5000, variance_ratio=2.5):
        self.window_size = window_size
        self.variance_ratio = variance_ratio
        self.results_window = []
        self.seasonality_detected = False
        self.pattern_count = 0

    def update(self, value):
        self.results_window.append(float(value))

        if len(self.results_window) > self.window_size:
            self.results_window.pop(0)

        if len(self.results_window) < self.window_size:
            return

        sub_size = self.window_size // 4
        variances = []

        for i in range(4):
            sub_window = self.results_window[i * sub_size:(i + 1) * sub_size]
            if len(sub_window) > 1:
                mean = sum(sub_window) / len(sub_window)
                var = sum((x - mean) ** 2 for x in sub_window) / len(sub_window)
                variances.append(var)

        if len(variances) == 4:
            avg_var = sum(variances) / len(variances)

            if avg_var > 0:
                var_of_vars = sum((v - avg_var) ** 2 for v in variances) / len(variances)
                ratio = var_of_vars / avg_var

                if ratio > self.variance_ratio:
                    self.seasonality_detected = True
                    self.pattern_count += 1

    def reset(self):
        self.results_window = []
        self.seasonality_detected = False
        self.pattern_count = 0


class AdaptiveAutoMLEngine:
    def __init__(self):
        self.base_models = build_base_models()
        self.models = clone_models(self.base_models)

        self.bandit = create_bandit(
            bandit_type=BANDIT_TYPE,
            arms=self.models.keys(),
            epsilon=EPSILON,
            c=UCB1_C,
        )

        self.metrics = MetricsStore(rolling_window_size=ROLLING_WINDOW_SIZE)

        self.adwin_detector = drift.ADWIN(delta=ADWIN_DELTA)

        self.ph_detector = PageHinkleyDriftDetector(
            threshold=PH_THRESHOLD,
            delta=PH_DELTA,
        )

        self.seasonality_detector = SeasonalityDetector(
            window_size=SEASONALITY_WINDOW,
            variance_ratio=SEASONALITY_VARIANCE_RATIO,
        )

        self.model_scores = {
            name: {"correct": 0, "seen": 0}
            for name in self.models
        }

        self.selection_counts = {
            name: 0
            for name in self.models
        }

        self.current_model_name = None
        self.instance_count = 0

        self.cooldown_remaining = 0
        self.last_switch_reason = None
        self.last_regret = 0.0

        self.last_candidate_model = None
        self.last_candidate_score = 0.0
        self.last_current_score = 0.0
        self.last_score_gain = 0.0
        self.last_switch_allowed = False

    def _reward(self, correct, latency_ms):
        latency_seconds = latency_ms / 1000.0
        return float(correct) - LATENCY_PENALTY_WEIGHT * latency_seconds

    def _model_accuracy(self, model_name):
        seen = self.model_scores[model_name]["seen"]
        correct = self.model_scores[model_name]["correct"]
        return 0.0 if seen == 0 else correct / seen

    def _model_rolling_accuracy(self, model_name):
        return self.metrics.get_model_rolling_accuracy(model_name)

    def _model_rolling_count(self, model_name):
        results = self.metrics.model_rolling_results.get(model_name)
        return 0 if not results else len(results)

    def _adwin_detected(self):
        return bool(
            getattr(self.adwin_detector, "drift_detected", False)
            or getattr(self.adwin_detector, "change_detected", False)
        )

    def _select_model_with_bandit(self):
        candidate = self.bandit.select_arm()

        if candidate not in self.models:
            candidate = next(iter(self.models))

        previous = self.current_model_name
        self.last_candidate_model = candidate

        if previous is None:
            self.current_model_name = candidate
            self.metrics.current_model_name = candidate
            self.selection_counts[candidate] += 1

            self.last_switch_reason = "initial_selection"
            self.last_regret = 0.0
            self.last_candidate_score = float(self.bandit.values.get(candidate, 0.0))
            self.last_current_score = 0.0
            self.last_score_gain = 0.0
            self.last_switch_allowed = True

            self.metrics.set_switch_context(
                reason=self.last_switch_reason,
                instance_index=self.instance_count,
                regret=0.0,
            )

            return candidate

        if candidate == previous:
            self.selection_counts[previous] += 1

            self.last_switch_reason = None
            self.last_regret = 0.0
            self.last_candidate_score = float(self.bandit.values.get(candidate, 0.0))
            self.last_current_score = self.last_candidate_score
            self.last_score_gain = 0.0
            self.last_switch_allowed = False

            self.metrics.set_switch_context(
                reason=None,
                instance_index=self.instance_count,
                regret=0.0,
            )

            return previous

        previous_score = self._model_rolling_accuracy(previous)
        candidate_score = self._model_rolling_accuracy(candidate)
        reliable_scores = {
            name: self._model_rolling_accuracy(name)
            for name in self.models
            if self._model_rolling_count(name) >= MIN_MODEL_EVALS_BEFORE_SWITCH
        }
        best_score = max(reliable_scores.values()) if reliable_scores else previous_score

        score_gain = candidate_score - previous_score
        active_degradation = best_score - previous_score

        enough_samples = self.instance_count >= MIN_SAMPLES_BEFORE_SWITCH
        cooldown_ok = self.cooldown_remaining <= 0
        candidate_better = candidate_score > previous_score
        better_enough = score_gain >= SWITCH_MARGIN
        active_model_degraded = active_degradation >= ACTIVE_DEGRADATION_THRESHOLD
        confidence_ok = score_gain >= CONFIDENCE_THRESHOLD
        candidate_reliable = (
            self._model_rolling_count(candidate) >= MIN_MODEL_EVALS_BEFORE_SWITCH
            and self.bandit.counts.get(candidate, 0) > 0
        )
        current_reliable = (
            self._model_rolling_count(previous) >= MIN_MODEL_EVALS_BEFORE_SWITCH
            and self.bandit.counts.get(previous, 0) > 0
        )

        should_switch = (
            enough_samples
            and cooldown_ok
            and candidate_reliable
            and current_reliable
            and candidate_better
            and better_enough
            and confidence_ok
            and (active_model_degraded or better_enough)
        )

        self.last_regret = max(0.0, best_score - previous_score)
        self.last_candidate_score = candidate_score
        self.last_current_score = previous_score
        self.last_score_gain = score_gain
        self.last_switch_allowed = should_switch

        if should_switch:
            self.metrics.register_model_switch(previous, candidate)

            self.current_model_name = candidate
            self.metrics.current_model_name = candidate
            self.selection_counts[candidate] += 1
            self.cooldown_remaining = SWITCH_COOLDOWN

            self.last_switch_reason = (
                f"stable_bandit_switch: {previous} -> {candidate} | "
                f"old_score={previous_score:.4f} | "
                f"new_score={candidate_score:.4f} | "
                f"gain={score_gain:.4f} | "
                f"regret={self.last_regret:.4f}"
            )

            self.metrics.set_switch_context(
                reason=self.last_switch_reason,
                instance_index=self.instance_count + 1,
                regret=self.last_regret,
            )

            return candidate

        self.selection_counts[previous] += 1

        self.last_switch_reason = (
            f"switch_blocked: candidate={candidate} | "
            f"current={previous} | "
            f"old_score={previous_score:.4f} | "
            f"new_score={candidate_score:.4f} | "
            f"gain={score_gain:.4f} | "
            f"cooldown_ok={cooldown_ok} | "
            f"enough_samples={enough_samples} | "
            f"candidate_reliable={candidate_reliable} | "
            f"current_reliable={current_reliable}"
        )

        self.metrics.set_switch_context(
            reason=self.last_switch_reason,
            instance_index=self.instance_count,
            regret=self.last_regret,
        )

        return previous

    def _reset_on_drift(self):
        if not DRIFT_RESET_ENABLED:
            return {
                "reset_applied": False,
                "reset_type": None,
                "reset_reason": "drift_reset_disabled",
                "reset_actions": [],
                "active_model_before_reset": self.current_model_name,
                "active_model_after_reset": self.current_model_name,
            }

        active_model_before_reset = self.current_model_name
        reset_actions = [
            "bandit_reset",
            "cooldown_reset",
            "adwin_reset",
        ]
        if PH_RESET_ENABLED:
            reset_actions.append("page_hinkley_reset")

        logger.info(
            "[INFO] Drift detected at instance %s: applying light_soft_reset "
            "(actions=%s, active_model=%s)",
            self.instance_count + 1,
            ",".join(reset_actions),
            active_model_before_reset,
        )

        self.bandit.reset()

        # Drift handling is intentionally light: we reset selector/detector state
        # and cooldown only. Shadow metrics and online models continue
        # learning; no full retraining is claimed or performed here.
        self.cooldown_remaining = 0
        self.last_switch_reason = "light_soft_reset_after_ADWIN_PH_drift"
        self.last_regret = 0.0

        self.adwin_detector = drift.ADWIN(delta=ADWIN_DELTA)

        if PH_RESET_ENABLED:
            self.ph_detector.reset()

        self.metrics.set_reset_context(
            reason=self.last_switch_reason,
            instance_index=self.instance_count + 1,
            reset_type="light_soft_reset",
            actions=reset_actions,
        )

        return {
            "reset_applied": True,
            "reset_type": "light_soft_reset",
            "reset_reason": self.last_switch_reason,
            "reset_actions": reset_actions,
            "active_model_before_reset": active_model_before_reset,
            "active_model_after_reset": self.current_model_name,
        }

    def get_model_stats(self):
        return {
            name: {
                "seen": vals["seen"],
                "correct": vals["correct"],
                "accuracy": self._model_accuracy(name),
                "rolling_accuracy": self._model_rolling_accuracy(name),
                "selections": self.selection_counts.get(name, 0),
                "bandit_value": float(self.bandit.values.get(name, 0.0)),
            }
            for name, vals in self.model_scores.items()
        }

    def predict_only(self, x):
        predictions = {}

        for name, model in self.models.items():
            try:
                y_pred = model.predict_one(x)
                predictions[name] = int(y_pred) if y_pred is not None else 0
            except Exception as exc:
                logger.debug("Prediction failed for model %s: %s", name, exc)
                predictions[name] = 0

        active_model = self.current_model_name or self.bandit.best_arm()

        if active_model not in predictions:
            active_model = next(iter(predictions))

        confidence = max(
            0.0,
            min(1.0, float(self.bandit.values.get(active_model, 0.0))),
        )

        return {
            "prediction": predictions[active_model],
            "model_used": active_model,
            "confidence": confidence,
            "predictions": predictions,
        }

    def process_instance(self, x, y):
        start = time.perf_counter()
        y = int(y)

        predictions = {}

        for name, model in self.models.items():
            try:
                y_pred = model.predict_one(x)
                predictions[name] = int(y_pred) if y_pred is not None else 0
            except Exception as exc:
                logger.debug("Prediction failed for model %s: %s", name, exc)
                predictions[name] = 0

        for name, pred in predictions.items():
            correct = 1 if pred == y else 0
            self.metrics.update_model_result(name, correct)
            self.model_scores[name]["seen"] += 1
            self.model_scores[name]["correct"] += correct

        latency_ms = (time.perf_counter() - start) * 1000

        # Shadow evaluation feeds every arm, even when the model is not active.
        # The bandit proposes candidates from these online rewards, while the
        # stability filter below decides whether the active model may change.
        for name, pred in predictions.items():
            correct = 1 if pred == y else 0
            reward = self._reward(correct, latency_ms)
            try:
                self.bandit.update(name, reward)
            except Exception as exc:
                logger.debug("Bandit update failed for model %s: %s", name, exc)

        chosen_model = self._select_model_with_bandit()
        chosen_pred = predictions[chosen_model]
        chosen_correct = 1 if chosen_pred == y else 0

        self.metrics.update_prediction_result(
            correct=chosen_correct,
            latency_ms=latency_ms,
            prediction=chosen_pred,
            label=y,
        )

        reward = self._reward(chosen_correct, latency_ms)

        suspicious_perfect = self.metrics.is_suspicious_perfect_accuracy(
            min_samples=5000
        )

        adwin_detected = False
        ph_detected = False
        drift_detected = False

        if not suspicious_perfect:
            instant_error = 0 if chosen_correct == 1 else 1

            self.adwin_detector.update(instant_error)
            self.ph_detector.update(instant_error)

            adwin_detected = self._adwin_detected()
            ph_detected = self.ph_detector.drift_detected
            drift_detected = adwin_detected and ph_detected

        if drift_detected:
            self.metrics.register_drift()
            reset_info = self._reset_on_drift()
        else:
            reset_info = {
                "reset_applied": False,
                "reset_type": None,
                "reset_reason": None,
                "reset_actions": [],
                "active_model_before_reset": self.current_model_name,
                "active_model_after_reset": self.current_model_name,
            }

        if SEASONALITY_ENABLED:
            self.seasonality_detector.update(float(self.metrics.rolling_accuracy))

            if self.seasonality_detector.seasonality_detected:
                self.metrics.register_seasonality()

        for name, model in self.models.items():
            try:
                model.learn_one(x, y)
            except Exception as exc:
                logger.debug("Learning failed for model %s: %s", name, exc)

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        self.instance_count += 1
        self.metrics.current_model_name = self.current_model_name

        return {
            "chosen_model": chosen_model,
            "chosen_prediction": chosen_pred,
            "true_label": y,
            "correct": chosen_correct,
            "instant_reward": float(reward),
            "bandit_value": float(self.bandit.values.get(chosen_model, 0.0)),
            "drift_detected": drift_detected,
            "adwin_detected": adwin_detected,
            "page_hinkley_detected": ph_detected,
            "reset_info": reset_info,
            "reset_applied": reset_info["reset_applied"],
            "reset_type": reset_info["reset_type"],
            "reset_reason": reset_info["reset_reason"],
            "reset_actions": reset_info["reset_actions"],
            "active_model_before_reset": reset_info["active_model_before_reset"],
            "active_model_after_reset": reset_info["active_model_after_reset"],
            "cooldown_active": self.cooldown_remaining > 0,
            "cooldown_remaining": self.cooldown_remaining,
            "regret": self.last_regret,
            "last_switch_reason": self.last_switch_reason,
            "seasonality_detected": self.seasonality_detector.seasonality_detected,
            "metrics": self.metrics.to_dict(),
            "model_stats": self.get_model_stats(),
            "bandit_values": dict(self.bandit.values),
            "instance_count": self.instance_count,
            "current_model_name": self.current_model_name,
            "candidate_model": self.last_candidate_model,
            "candidate_score": self.last_candidate_score,
            "current_score": self.last_current_score,
            "score_gain": self.last_score_gain,
            "switch_allowed": self.last_switch_allowed,
        }
