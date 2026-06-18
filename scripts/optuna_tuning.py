#!/usr/bin/env python3
"""
Script de tuning offline avec Optuna pour les hyperparamètres du projet Auto-ML adaptatif.
Compatible avec les versions River où KNNADWINClassifier et window_size ne sont pas disponibles.
"""

import sys
import json
import argparse
from pathlib import Path
from numbers import Number

import optuna
from optuna.trial import Trial
from river import compose, preprocessing, tree, linear_model, optim, naive_bayes, neighbors
from sklearn.metrics import accuracy_score, cohen_kappa_score

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import TRAIN_FILE, TEST_FILE
from app.data_loader import load_dataframe, split_features_target


def load_and_prepare_data(train_limit=3000, test_limit=1500):
    print("Chargement des données...")

    df_train = load_dataframe(str(TRAIN_FILE))
    df_test = load_dataframe(str(TEST_FILE))

    df_train = df_train.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_test = df_test.sample(frac=1.0, random_state=43).reset_index(drop=True)

    X_train, y_train = split_features_target(df_train)
    X_test, y_test = split_features_target(df_test)

    train_limit = min(len(X_train), train_limit)
    test_limit = min(len(X_test), test_limit)

    X_train = X_train.iloc[:train_limit]
    y_train = y_train.iloc[:train_limit]
    X_test = X_test.iloc[:test_limit]
    y_test = y_test.iloc[:test_limit]

    return X_train, y_train, X_test, y_test


def build_preprocessor():
    return compose.TransformerUnion(
        compose.SelectType(Number) | preprocessing.StandardScaler(),
        compose.SelectType(str) | preprocessing.OneHotEncoder(),
    )


def create_model(trial: Trial, model_name: str):
    common_preprocessor = build_preprocessor()

    if model_name == "hoeffding_tree":
        grace_period = trial.suggest_int("ht_grace_period", 10, 200)
        split_criterion = trial.suggest_categorical(
            "ht_split_criterion",
            ["gini", "info_gain"],
        )

        return compose.Pipeline(
            common_preprocessor,
            tree.HoeffdingTreeClassifier(
                grace_period=grace_period,
                split_criterion=split_criterion,
            ),
        )

    if model_name == "logreg_online":
        learning_rate = trial.suggest_float(
            "lr_learning_rate",
            0.001,
            0.1,
            log=True,
        )

        return compose.Pipeline(
            common_preprocessor,
            linear_model.LogisticRegression(
                optimizer=optim.SGD(lr=learning_rate),
            ),
        )

    if model_name == "naive_bayes":
        return compose.Pipeline(
            common_preprocessor,
            naive_bayes.GaussianNB(),
        )

    if model_name == "knn":
        n_neighbors = trial.suggest_int("knn_n_neighbors", 3, 20)

        return compose.Pipeline(
            common_preprocessor,
            neighbors.KNNClassifier(
                n_neighbors=n_neighbors,
            ),
        )

    raise ValueError(f"Modèle inconnu: {model_name}")


def evaluate_model(model, X_train, y_train, X_test, y_test):
    for idx in range(len(X_train)):
        x_dict = X_train.iloc[idx].to_dict()
        y = int(y_train.iloc[idx])
        model.learn_one(x_dict, y)

    predictions = []

    for idx in range(len(X_test)):
        x_dict = X_test.iloc[idx].to_dict()
        pred = model.predict_one(x_dict)
        pred = int(pred) if pred is not None else 0
        predictions.append(pred)

    accuracy = accuracy_score(y_test, predictions)
    kappa = cohen_kappa_score(y_test, predictions)

    if kappa != kappa:
        kappa = 0.0

    score = 0.7 * accuracy + 0.3 * kappa

    return score, accuracy, kappa


def objective(trial: Trial, X_train, y_train, X_test, y_test):
    model_name = trial.suggest_categorical(
        "model",
        ["hoeffding_tree", "logreg_online", "naive_bayes", "knn"],
    )

    try:
        model = create_model(trial, model_name)
        score, accuracy, kappa = evaluate_model(
            model,
            X_train,
            y_train,
            X_test,
            y_test,
        )

        print(
            f"Model: {model_name} | "
            f"Acc: {accuracy:.4f} | "
            f"Kappa: {kappa:.4f} | "
            f"Score: {score:.4f}"
        )

        return score

    except Exception as exc:
        print(f"✗ Erreur modèle {model_name}: {exc}")
        return 0.0


def save_best_params(study):
    best_params = study.best_params.copy()
    model_name = best_params.get("model", "unknown")

    output_file = Path(__file__).resolve().parent.parent / "best_hyperparams.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Meilleurs paramètres sauvegardés dans {output_file}")
    print(f"  Modèle: {model_name}")
    print(f"  Score: {study.best_value:.4f}")
    print(f"  Paramètres: {json.dumps(best_params, indent=2, ensure_ascii=False)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=8)
    parser.add_argument("--train-limit", type=int, default=3000)
    parser.add_argument("--test-limit", type=int, default=1500)
    args = parser.parse_args()

    print("=" * 60)
    print("Auto-ML Tuning avec Optuna")
    print("=" * 60)

    X_train, y_train, X_test, y_test = load_and_prepare_data(
        train_limit=args.train_limit,
        test_limit=args.test_limit,
    )
    print(f"✓ Données chargées: {len(X_train)} train, {len(X_test)} test")

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
    )

    print("\nDémarrage de l'optimisation...\n")

    study.optimize(
        lambda trial: objective(trial, X_train, y_train, X_test, y_test),
        n_trials=args.n_trials,
        show_progress_bar=True,
    )

    save_best_params(study)

    print("\n" + "=" * 60)
    print("✓ Tuning terminé avec succès")
    print("=" * 60)

    return study.best_trial


if __name__ == "__main__":
    main()
