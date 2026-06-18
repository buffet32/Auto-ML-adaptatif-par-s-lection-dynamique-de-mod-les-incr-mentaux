from copy import deepcopy
from numbers import Number
import json
from pathlib import Path

import numpy as np
from river import compose, preprocessing, tree, linear_model, optim, naive_bayes, neighbors, drift
from sklearn.linear_model import SGDClassifier as SklearnSGDClassifier
from sklearn.feature_extraction import DictVectorizer


class SGDClassifierWrapper:
    def __init__(self, loss="log_loss", random_state=42):
        self.model = SklearnSGDClassifier(
            loss=loss,
            random_state=random_state,
            max_iter=1,
            tol=None,
            warm_start=False,
        )
        self.vectorizer = DictVectorizer(sparse=False)
        self.is_initialized = False

    def _sanitize_features(self, x):
        sanitized = {}
        for key, value in x.items():
            if value is None:
                continue
            if isinstance(value, (np.integer, np.floating)):
                sanitized[key] = value.item()
            elif isinstance(value, (int, float, bool, str)):
                sanitized[key] = value
            else:
                sanitized[key] = str(value)
        return sanitized

    def _prepare_features(self, x, fit=False):
        feature_dict = self._sanitize_features(x)

        if not feature_dict:
            raise ValueError("Aucune feature disponible pour SGDClassifierWrapper")

        if fit and not self.is_initialized:
            self.vectorizer.fit([feature_dict])
            self.is_initialized = True

        if not self.is_initialized:
            raise ValueError("SGDClassifierWrapper doit être entraîné avant predict_one")

        return self.vectorizer.transform([feature_dict])

    def predict_one(self, x):
        if not self.is_initialized:
            return 0
        features = self._prepare_features(x)
        return int(self.model.predict(features)[0])

    def learn_one(self, x, y):
        y = int(y)
        features = self._prepare_features(x, fit=not self.is_initialized)

        if not hasattr(self.model, "classes_"):
            self.model.partial_fit(features, [y], classes=np.array([0, 1]))
        else:
            self.model.partial_fit(features, [y])

        return self


def build_common_preprocessor():
    return compose.TransformerUnion(
        compose.SelectType(Number) | preprocessing.StandardScaler(),
        compose.SelectType(str) | preprocessing.OneHotEncoder(),
    )


class KNNADWINWrapper:
    """
    Variante simple et explicable de k-NN adaptatif.

    River ne fournit pas toujours un KNN_ADWIN natif selon la version installée.
    Ce wrapper couple donc KNNClassifier avec un ADWIN local qui surveille
    l'erreur du modèle. En cas de dérive, seul l'historique k-NN est réinitialisé
    puis l'instance courante est apprise; ce n'est pas un réentraînement complet.
    """

    def __init__(self, n_neighbors=5, delta=0.002):
        self.n_neighbors = n_neighbors
        self.delta = delta
        self.drift_count = 0
        self.last_drift_detected = False
        self._reset_model()
        self._reset_detector()

    def _reset_model(self):
        self.model = compose.Pipeline(
            build_common_preprocessor(),
            neighbors.KNNClassifier(n_neighbors=self.n_neighbors),
        )

    def _reset_detector(self):
        self.adwin = drift.ADWIN(delta=self.delta)

    def _adwin_detected(self):
        return bool(
            getattr(self.adwin, "drift_detected", False)
            or getattr(self.adwin, "change_detected", False)
        )

    def predict_one(self, x):
        prediction = self.model.predict_one(x)
        return int(prediction) if prediction is not None else 0

    def learn_one(self, x, y):
        y = int(y)
        prediction = self.predict_one(x)
        error = 0 if prediction == y else 1

        self.adwin.update(error)
        self.last_drift_detected = self._adwin_detected()

        if self.last_drift_detected:
            self.drift_count += 1
            self._reset_model()
            self._reset_detector()

        self.model.learn_one(x, y)
        return self


def load_optuna_params():
    params_file = Path(__file__).resolve().parent.parent / "best_hyperparams.json"

    if not params_file.exists():
        return {}

    try:
        with open(params_file, "r", encoding="utf-8") as f:
            params = json.load(f)
        return params if isinstance(params, dict) else {}
    except Exception:
        return {}


def build_base_models():
    optuna_params = load_optuna_params()

    return {
        "hoeffding_tree": compose.Pipeline(
            build_common_preprocessor(),
            tree.HoeffdingTreeClassifier(
                grace_period=optuna_params.get("ht_grace_period", 100),
                split_criterion=optuna_params.get("ht_split_criterion", "gini"),
            ),
        ),

        "logreg_online": compose.Pipeline(
            build_common_preprocessor(),
            linear_model.LogisticRegression(
                optimizer=optim.SGD(
                    lr=optuna_params.get("lr_learning_rate", 0.01)
                )
            ),
        ),

        "naive_bayes": compose.Pipeline(
            build_common_preprocessor(),
            naive_bayes.GaussianNB(),
        ),

        "knn": compose.Pipeline(
            build_common_preprocessor(),
            neighbors.KNNClassifier(
                n_neighbors=optuna_params.get("knn_n_neighbors", 5),
            ),
        ),

        "knn_adwin": KNNADWINWrapper(
            n_neighbors=optuna_params.get("knn_n_neighbors", 5),
            delta=optuna_params.get("knn_adwin_delta", 0.002),
        ),

        "sgd_classifier": SGDClassifierWrapper(
            loss="log_loss",
            random_state=42,
        ),
    }


def clone_models(models: dict) -> dict:
    return {name: deepcopy(model) for name, model in models.items()}
