from collections import defaultdict, deque
import time

import psutil
from sklearn.metrics import cohen_kappa_score


class MetricsStore:
    def __init__(self, rolling_window_size=10000):
        self.rolling_window_size = rolling_window_size

        self.global_seen = 0
        self.global_correct = 0

        self.rolling_results = deque(maxlen=rolling_window_size)
        self.rolling_predictions = deque(maxlen=rolling_window_size)
        self.rolling_labels = deque(maxlen=rolling_window_size)

        self.global_predictions = []
        self.global_labels = []

        self.model_rolling_results = defaultdict(
            lambda: deque(maxlen=rolling_window_size)
        )

        self.model_switches = 0
        self.drift_count = 0
        self.current_model_name = None

        self.last_switch_reason = None
        self.last_switch_event_reason = None
        self.last_switch_instance = None
        self.last_switch_old_model = None
        self.last_switch_new_model = None
        self.last_regret = 0.0

        self.last_reset_reason = None
        self.last_reset_instance = None
        self.last_reset_type = None
        self.last_reset_actions = []

        self.avg_latency_ms = 0.0
        self.latency_count = 0

        self.seasonality_detected = False
        self.seasonality_count = 0
        self.last_variance_window = 0.0

    def update_prediction_result(self, correct: int, latency_ms: float, prediction=None, label=None):
        self.global_seen += 1
        self.global_correct += int(correct)
        self.rolling_results.append(int(correct))

        if prediction is not None and label is not None:
            self.rolling_predictions.append(int(prediction))
            self.rolling_labels.append(int(label))
            self.global_predictions.append(int(prediction))
            self.global_labels.append(int(label))

        self.latency_count += 1
        self.avg_latency_ms += (latency_ms - self.avg_latency_ms) / self.latency_count

    def update_model_result(self, model_name: str, correct: int):
        self.model_rolling_results[model_name].append(int(correct))

    def get_model_rolling_accuracy(self, model_name: str):
        results = self.model_rolling_results.get(model_name)
        if not results:
            return 0.0
        return sum(results) / len(results)

    def set_switch_context(self, *, reason: str | None, instance_index: int | None, regret: float | None = None):
        self.last_switch_reason = reason

        if reason and reason.startswith("stable_bandit_switch"):
            self.last_switch_instance = instance_index
            self.last_switch_event_reason = reason

        if regret is not None:
            self.last_regret = float(regret)

    def reset_rolling(self):
        self.rolling_results.clear()
        self.rolling_predictions.clear()
        self.rolling_labels.clear()

        self.model_rolling_results = defaultdict(
            lambda: deque(maxlen=self.rolling_window_size)
        )

        self.seasonality_detected = False
        self.last_switch_reason = None
        self.last_switch_event_reason = None
        self.last_switch_instance = None
        self.last_switch_old_model = None
        self.last_switch_new_model = None
        self.last_regret = 0.0

    def set_reset_context(self, *, reason: str, instance_index: int, reset_type: str, actions: list[str]):
        self.last_reset_reason = reason
        self.last_reset_instance = int(instance_index)
        self.last_reset_type = reset_type
        self.last_reset_actions = list(actions)

    def is_suspicious_perfect_accuracy(self, min_samples: int = 5000) -> bool:
        try:
            return (
                self.global_seen >= min_samples
                and len(self.rolling_results) > 0
                and float(self.rolling_accuracy) == 1.0
                and float(self.global_accuracy) == 1.0
            )
        except Exception:
            return False

    def register_model_switch(self, previous_model_name: str, new_model_name: str):
        if previous_model_name is None:
            self.current_model_name = new_model_name
            return False

        if previous_model_name != new_model_name:
            self.model_switches += 1
            self.current_model_name = new_model_name
            self.last_switch_old_model = previous_model_name
            self.last_switch_new_model = new_model_name
            return True

        self.current_model_name = new_model_name
        return False

    def register_drift(self):
        self.drift_count += 1

    def register_seasonality(self):
        if not self.seasonality_detected:
            self.seasonality_count += 1

        self.seasonality_detected = True

    @property
    def global_accuracy(self):
        if self.global_seen == 0:
            return 0.0
        return self.global_correct / self.global_seen

    @property
    def rolling_accuracy(self):
        if not self.rolling_results:
            return 0.0
        return sum(self.rolling_results) / len(self.rolling_results)

    @property
    def global_kappa(self):
        if len(self.global_labels) < 2:
            return 0.0

        try:
            unique_values = set(self.global_labels + self.global_predictions)

            if len(unique_values) < 2:
                return 0.0

            kappa = cohen_kappa_score(
                self.global_labels,
                self.global_predictions,
            )

            if kappa != kappa:
                return 0.0

            return max(-1.0, min(1.0, float(kappa)))

        except Exception:
            return 0.0

    @property
    def rolling_kappa(self):
        if len(self.rolling_labels) < 2:
            return 0.0

        try:
            labels = list(self.rolling_labels)
            predictions = list(self.rolling_predictions)

            unique_values = set(labels + predictions)

            if len(unique_values) < 2:
                return 0.0

            kappa = cohen_kappa_score(labels, predictions)

            if kappa != kappa:
                return 0.0

            return max(-1.0, min(1.0, float(kappa)))

        except Exception:
            return 0.0

    @property
    def kappa(self):
        return self.rolling_kappa

    def system_stats(self):
        return {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_percent": psutil.virtual_memory().percent,
            "timestamp": time.time(),
        }

    def to_dict(self):
        stats = self.system_stats()

        return {
            "global_seen": self.global_seen,
            "global_correct": self.global_correct,

            "accuracy": self.global_accuracy,
            "global_accuracy": self.global_accuracy,
            "rolling_accuracy": self.rolling_accuracy,

            "kappa": self.kappa,
            "global_kappa": self.global_kappa,
            "rolling_kappa": self.rolling_kappa,

            "model_rolling_accuracy": {
                model_name: self.get_model_rolling_accuracy(model_name)
                for model_name in self.model_rolling_results.keys()
            },

            "model_switches": self.model_switches,
            "drift_count": self.drift_count,

            "seasonality_count": self.seasonality_count,
            "seasonality_detected": self.seasonality_detected,

            "current_model_name": self.current_model_name,

            "last_switch_reason": self.last_switch_reason,
            "last_switch_event_reason": self.last_switch_event_reason,
            "last_switch_instance": self.last_switch_instance,
            "last_switch_old_model": self.last_switch_old_model,
            "last_switch_new_model": self.last_switch_new_model,
            "last_regret": self.last_regret,

            "last_reset_reason": self.last_reset_reason,
            "last_reset_instance": self.last_reset_instance,
            "last_reset_type": self.last_reset_type,
            "last_reset_actions": self.last_reset_actions,

            "avg_latency_ms": self.avg_latency_ms,

            "cpu_percent": stats["cpu_percent"],
            "ram_percent": stats["ram_percent"],
            "timestamp": stats["timestamp"],
        }
