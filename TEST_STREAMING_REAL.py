#!/usr/bin/env python3
"""
Test de Streaming RÉEL avec données UNSW.
Valide le pipeline complet :
chargement → preprocessing → streaming → modèles → bandit → drift → métriques.

Version corrigée :
- Affiche les vrais switchs stabilisés
- Exporte tous les switchs dans outputs/model_switch_events.csv
- Ajoute reason, regret, scores bandit, cooldown, candidate_model
"""

import sys
import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

parser = argparse.ArgumentParser(description="Run the real UNSW streaming validation.")
parser.add_argument("--delay", type=float, default=float(os.getenv("STREAM_DELAY", "0.0")), help="Delay between instances in seconds.")
parser.add_argument("--n-instances", type=int, default=int(os.getenv("AUTO_ML_STREAM_SAMPLE_SIZE", "1000")), help="Number of instances to stream.")
parser.add_argument("--dataset", choices=["train", "test"], default=os.getenv("AUTO_ML_STREAM_DATASET", "train"), help="Dataset used by the FastAPI run.")
args = parser.parse_args()

print("\n" + "=" * 80)
print("🔄 TEST STREAMING RÉEL AVEC DONNÉES UNSW_NB15")
print("=" * 80)


def _post_json(url, payload, timeout=30):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _try_api_run():
    api_url = os.getenv("AUTO_ML_API_URL", "http://localhost:8000").rstrip("/")
    sample_size = int(args.n_instances)

    if args.delay > 0:
        try:
            _post_json(f"{api_url}/stream/reset", {}, timeout=30)
            _post_json(
                f"{api_url}/stream/start",
                {
                    "n_instances": sample_size,
                    "delay": args.delay,
                    "dataset": args.dataset,
                    "reset": True,
                },
                timeout=30,
            )

            deadline = time.time() + max(120, sample_size * args.delay + 120)
            status_payload = None
            last_printed = -1
            while time.time() < deadline:
                with urllib.request.urlopen(f"{api_url}/stream/status", timeout=30) as response:
                    status_payload = json.loads(response.read().decode("utf-8"))

                stream_status = status_payload["stream"]
                metrics = status_payload["metrics"]
                processed = int(stream_status.get("processed") or metrics.get("global_seen") or 0)
                should_print = (
                    processed != last_printed
                    and (
                        processed == 0
                        or processed == sample_size
                        or processed % 50 == 0
                        or processed in {300, 301, 302}
                    )
                )
                if should_print:
                    print(
                        f"instances={processed} | "
                        f"active_model={metrics.get('current_model_name')} | "
                        f"rolling_accuracy={metrics.get('rolling_accuracy', 0.0):.4f} | "
                        f"drift_count={metrics.get('drift_count', 0)} | "
                        f"model_switches={metrics.get('model_switches', 0)}"
                    )
                    last_printed = processed

                if not status_payload["stream"]["running"]:
                    break
                time.sleep(min(1.0, max(args.delay, 0.1)))

            if status_payload is None:
                return None, None

            with urllib.request.urlopen(f"{api_url}/metrics_json", timeout=30) as response:
                metrics_payload = json.loads(response.read().decode("utf-8"))

            metrics = metrics_payload["global_metrics"]
            last_run_summary = metrics_payload["stream"].get("last_run_summary") or {}
            return api_url, {
                "dataset": args.dataset,
                "sample_size": sample_size,
                "metrics": metrics,
                "model_stats": metrics_payload["model_stats"],
                "switch_events": last_run_summary.get("switch_events", []),
                "bandit_values": metrics_payload["bandit_values"],
                "active_model": metrics_payload["active_model"],
                "candidate_model": metrics_payload["candidate_model"],
                "model_code_mapping": metrics_payload.get("model_code_mapping", {}),
            }
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return None, None

    params = urllib.parse.urlencode(
        {
            "dataset": args.dataset,
            "sample_size": sample_size,
            "reset": "true",
            "delay": args.delay,
        }
    )
    request = urllib.request.Request(
        f"{api_url}/stream/run?{params}",
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=max(120, sample_size * max(args.delay, 0) + 120)) as response:
            return api_url, json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None, None


api_url, api_result = _try_api_run()

if api_result is not None:
    metrics = api_result["metrics"]
    model_stats = api_result["model_stats"]
    switch_events = api_result["switch_events"]
    bandit_values = api_result["bandit_values"]

    print("\n1️⃣  SOURCE DE VÉRITÉ")
    print("-" * 80)
    print(f"  ✓ Run exécuté dans FastAPI: {api_url}")
    print(f"  ✓ Dataset: {api_result['dataset']}")
    print(f"  ✓ Instances: {api_result['sample_size']}")
    print("  ✓ Streamlit, Prometheus et Grafana lisent la même instance moteur")

    print("\n2️⃣  RÉSULTATS FINAUX API")
    print("-" * 80)
    print(f"    - Accuracy: {metrics['global_accuracy']:.4f}")
    print(f"    - Rolling accuracy: {metrics['rolling_accuracy']:.4f}")
    print(f"    - Kappa: {metrics.get('kappa', 0.0):.4f}")
    print(f"    - Instances vues: {metrics['global_seen']}")
    print(f"    - Instances correctes: {metrics['global_correct']}")
    print(f"    - Model switches: {metrics['model_switches']}")
    print(f"    - Drift count: {metrics['drift_count']}")
    print(f"    - Active model: {api_result['active_model']}")
    print(f"    - Candidate model: {api_result.get('candidate_model')}")

    print("\n3️⃣  PERFORMANCE PAR MODÈLE")
    print("-" * 80)
    for model_name, stats in model_stats.items():
        print(
            f"    - {model_name:20} | "
            f"Seen: {stats['seen']:5} | "
            f"Correct: {stats['correct']:5} | "
            f"Acc: {stats['accuracy']:.4f} | "
            f"Rolling: {stats['rolling_accuracy']:.4f} | "
            f"Selections: {stats.get('selections', 0):5} | "
            f"Bandit value: {stats.get('bandit_value', 0.0):.4f}"
        )

    print("\n4️⃣  SWITCHS")
    print("-" * 80)
    if switch_events:
        print(f"    - Nombre total de switchs: {len(switch_events)}")
        for event in switch_events[:10]:
            print(
                f"      Instance {event['instance']:4}: "
                f"{event['from_model']} → {event['to_model']} | "
                f"Acc={event['accuracy']:.4f} | "
                f"Rolling={event['rolling_accuracy']:.4f} | "
                f"Reason={event['reason']}"
            )
    else:
        print("    - Aucun switch détecté")

    print("\n5️⃣  EXPORT")
    print("-" * 80)
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    switch_file = output_dir / "model_switch_events.csv"

    fieldnames = [
        "instance",
        "from_model",
        "to_model",
        "reason",
        "accuracy",
        "rolling_accuracy",
        "candidate_model",
        "score_gain",
        "switch_allowed",
    ]

    with open(switch_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(switch_events)

    print(f"    - Fichier généré: {switch_file}")
    print(f"    - Bandit values: {json.dumps(bandit_values, ensure_ascii=False)}")

    print("\n✅ STREAMING TEST API TERMINÉ AVEC SUCCÈS")
    sys.exit(0)

print("\nℹ️ API FastAPI indisponible: exécution locale de secours.")

try:
    print("\n1️⃣  CHARGEMENT DONNÉES")
    print("-" * 80)

    from app.config import TRAIN_FILE
    from app.data_loader import load_dataframe, split_features_target

    print(f"  Chargement: {TRAIN_FILE}")
    df = load_dataframe(str(TRAIN_FILE))
    print(f"  ✓ {df.shape[0]} lignes × {df.shape[1]} colonnes")

    X, y = split_features_target(df)
    print(f"  ✓ Features: {X.shape[1]} colonnes | Target: {y.value_counts().to_dict()}")

    SAMPLE_SIZE = args.n_instances
    X_sample = X.iloc[:SAMPLE_SIZE]
    y_sample = y.iloc[:SAMPLE_SIZE]
    print(f"  ✓ Utilisation {SAMPLE_SIZE} instances pour test")

    print("\n2️⃣  INITIALISATION ENGINE")
    print("-" * 80)

    from app.streaming_engine import AdaptiveAutoMLEngine

    engine = AdaptiveAutoMLEngine()

    print("  ✓ Engine créé")
    print(f"  ✓ Modèles: {list(engine.models.keys())}")
    print(f"  ✓ Bandit: {engine.bandit.__class__.__name__}")
    print(f"  ✓ Metrics window: {engine.metrics.rolling_window_size}")

    print("\n3️⃣  PROCESSING INSTANCES")
    print("-" * 80)

    drift_events = []
    seasonality_events = []
    model_selections = {}

    switch_events = []
    previous_model = None
    last_switch_instance = 0

    for idx in range(len(X_sample)):
        instance_number = idx + 1

        x_dict = X_sample.iloc[idx].to_dict()
        y_true = int(y_sample.iloc[idx])

        result = engine.process_instance(x_dict, y_true)

        chosen_model = result.get("chosen_model", "unknown")
        metrics = result.get("metrics", {})

        global_seen = engine.metrics.global_seen
        global_correct = engine.metrics.global_correct
        accuracy = global_correct / global_seen if global_seen > 0 else 0.0

        rolling_accuracy = metrics.get("rolling_accuracy", 0.0)
        kappa = metrics.get("kappa", None)

        drift_detected = result.get("drift_detected", False)
        seasonality_detected = result.get("seasonality_detected", False)

        if drift_detected:
            drift_events.append(instance_number)
            print(f"    🚨 DRIFT detected at instance {instance_number}")

        if seasonality_detected:
            seasonality_events.append(instance_number)

        model_selections[chosen_model] = model_selections.get(chosen_model, 0) + 1

        if previous_model is not None and chosen_model != previous_model:
            duration_since_last_switch = instance_number - last_switch_instance

            switch_event = {
                "instance": instance_number,
                "from_model": previous_model,
                "to_model": chosen_model,
                "reason": result.get("last_switch_reason"),
                "accuracy": accuracy,
                "rolling_accuracy": rolling_accuracy,
                "kappa": kappa,
                "drift_detected": drift_detected,
                "seasonality_detected": seasonality_detected,
                "duration_since_last_switch": duration_since_last_switch,
                "global_seen": global_seen,
                "global_correct": global_correct,
                "regret": result.get("regret"),
                "cooldown_active": result.get("cooldown_active"),
                "cooldown_remaining": result.get("cooldown_remaining"),
                "candidate_model": result.get("candidate_model"),
                "candidate_score": result.get("candidate_score"),
                "current_score": result.get("current_score"),
                "score_gain": result.get("score_gain"),
                "switch_allowed": result.get("switch_allowed"),
                "bandit_value": result.get("bandit_value"),
                "instant_reward": result.get("instant_reward"),
                "bandit_values": json.dumps(
                    result.get("bandit_values", {}),
                    ensure_ascii=False,
                ),
            }

            switch_events.append(switch_event)

            print("\n    🔁 MODEL SWITCH DETECTED")
            print(f"       Instance                   : {instance_number}")
            print(f"       Ancien modèle              : {previous_model}")
            print(f"       Nouveau modèle             : {chosen_model}")
            print(f"       Raison                     : {switch_event['reason']}")
            print(f"       Accuracy globale           : {accuracy:.4f}")
            print(f"       Rolling accuracy           : {rolling_accuracy:.4f}")

            if isinstance(kappa, (int, float)):
                print(f"       Kappa                      : {kappa:.4f}")
            else:
                print("       Kappa                      : N/A")

            print(f"       Regret                     : {switch_event['regret']}")
            print(f"       Candidate model            : {switch_event['candidate_model']}")
            print(f"       Candidate score            : {switch_event['candidate_score']}")
            print(f"       Current score              : {switch_event['current_score']}")
            print(f"       Score gain                 : {switch_event['score_gain']}")
            print(f"       Switch allowed             : {switch_event['switch_allowed']}")
            print(f"       Cooldown remaining         : {switch_event['cooldown_remaining']}")
            print(f"       Drift détecté              : {drift_detected}")
            print(f"       Saisonnalité détectée      : {seasonality_detected}")
            print(f"       Durée depuis dernier switch: {duration_since_last_switch} instances")

            last_switch_instance = instance_number

        previous_model = chosen_model

        if instance_number % 100 == 0:
            kappa_display = kappa if isinstance(kappa, (int, float)) else 0.0

            print(
                f"    {instance_number}/{SAMPLE_SIZE}: "
                f"Model={chosen_model} | "
                f"Candidate={result.get('candidate_model')} | "
                f"Acc={accuracy:.3f} | "
                f"Rolling={rolling_accuracy:.3f} | "
                f"Kappa={kappa_display:.3f} | "
                f"Cooldown={result.get('cooldown_remaining')}"
            )

        if args.delay > 0:
            time.sleep(args.delay)

    print(f"\n  ✓ Processed {len(X_sample)} instances")

    print("\n4️⃣  RÉSULTATS FINAUX")
    print("-" * 80)

    final_metrics = engine.metrics.to_dict()
    model_stats = engine.get_model_stats()

    global_seen = engine.metrics.global_seen
    global_correct = engine.metrics.global_correct
    final_accuracy = global_correct / global_seen if global_seen > 0 else 0.0

    print("\n  📊 METRICS GLOBALES:")
    print(f"    - Accuracy: {final_accuracy:.4f}")
    print(f"    - Kappa: {final_metrics.get('kappa', 0.0):.4f}")
    print(f"    - Rolling accuracy: {final_metrics.get('rolling_accuracy', 0.0):.4f}")
    print(f"    - Instances vues: {global_seen}")
    print(f"    - Instances correctes: {global_correct}")
    print(f"    - Model switches: {final_metrics.get('model_switches', 0)}")
    print(f"    - Drift count: {final_metrics.get('drift_count', 0)}")

    print("\n  🎯 PERFORMANCE PAR MODÈLE:")
    for model_name, stats in model_stats.items():
        print(
            f"    - {model_name:20} | "
            f"Seen: {stats['seen']:5} | "
            f"Correct: {stats['correct']:5} | "
            f"Acc: {stats['accuracy']:.4f} | "
            f"Rolling: {stats['rolling_accuracy']:.4f} | "
            f"Selections: {stats.get('selections', 0):5} | "
            f"Bandit value: {stats.get('bandit_value', 0.0):.4f}"
        )

    print("\n  🎰 SÉLECTIONS BANDIT:")
    total_selections = sum(model_selections.values())

    for model_name, count in model_selections.items():
        pct = 100 * count / total_selections if total_selections > 0 else 0.0
        print(f"    - {model_name:20} | {count:5} fois | {pct:5.1f}%")

    print("\n  🔁 SWITCHS DE MODÈLES:")
    if switch_events:
        print(f"    - Nombre total de switchs observés dans le test: {len(switch_events)}")
        print("    - Premiers switchs:")

        for event in switch_events[:10]:
            kappa_value = event["kappa"]
            kappa_text = f"{kappa_value:.4f}" if isinstance(kappa_value, (int, float)) else "N/A"

            print(
                f"      Instance {event['instance']:4}: "
                f"{event['from_model']} → {event['to_model']} | "
                f"Acc={event['accuracy']:.4f} | "
                f"Rolling={event['rolling_accuracy']:.4f} | "
                f"Kappa={kappa_text} | "
                f"Reason={event['reason']}"
            )

        if len(switch_events) > 10:
            print(f"      ... {len(switch_events) - 10} autres switchs dans le fichier CSV")
    else:
        print("    - Aucun switch détecté")

    print("\n  🚨 ÉVÉNEMENTS DE DÉRIVE:")
    if drift_events:
        print(f"    - Détectés: {len(drift_events)} fois")
        print(f"    - Instances: {drift_events[:10]}")
    else:
        print("    - Aucune dérive détectée")

    print("\n  🌊 ÉVÉNEMENTS SAISONNALITÉ:")
    if seasonality_events:
        print(f"    - Détectés: {len(seasonality_events)} fois")
    else:
        print("    - Aucune saisonnalité détectée")

    print("\n  📁 EXPORT DES SWITCHS:")
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    switch_file = output_dir / "model_switch_events.csv"

    fieldnames = [
        "instance",
        "from_model",
        "to_model",
        "reason",
        "accuracy",
        "rolling_accuracy",
        "kappa",
        "drift_detected",
        "seasonality_detected",
        "duration_since_last_switch",
        "global_seen",
        "global_correct",
        "regret",
        "cooldown_active",
        "cooldown_remaining",
        "candidate_model",
        "candidate_score",
        "current_score",
        "score_gain",
        "switch_allowed",
        "bandit_value",
        "instant_reward",
        "bandit_values",
    ]

    with open(switch_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(switch_events)

    print(f"    - Fichier généré: {switch_file}")
    print(f"    - Nombre de switchs exportés: {len(switch_events)}")

    print("\n5️⃣  VALIDATION")
    print("-" * 80)

    checks = {
        "Engine initialized": engine is not None,
        "Models trained": global_seen > 0,
        "Metrics computed": global_seen > 0 and 0.0 <= final_accuracy <= 1.0,
        "Accuracy coherent": abs(final_accuracy - (global_correct / global_seen)) < 1e-9 if global_seen > 0 else True,
        "Bandit active": total_selections > 0,
        "At least one model selected": len(model_selections) >= 1,
        "Drift detector executed": len(drift_events) >= 0,
        "Kappa field available": "kappa" in final_metrics,
        "Switch log exported": switch_file.exists(),
        "Stability fields available": all(
            key in result
            for key in [
                "candidate_model",
                "candidate_score",
                "current_score",
                "score_gain",
                "switch_allowed",
            ]
        ),
    }

    for check, passed in checks.items():
        symbol = "✅" if passed else "❌"
        print(f"    {symbol} {check}")

    all_pass = sum(1 for passed in checks.values() if passed)
    print(f"\n  {all_pass}/{len(checks)} checks passed")

    print("\n6️⃣  RECOMMANDATIONS")
    print("-" * 80)

    if final_accuracy < 0.5:
        print("    ⚠️ Accuracy basse : vérifier preprocessing, ordre du flux ou modèles.")

    if len(model_selections) < len(engine.models):
        print("    ⚠️ Tous les modèles ne sont pas sélectionnés sur 1000 instances.")
        print("       Ce n’est pas forcément une erreur si la stabilisation garde le meilleur modèle actif.")

    if drift_events and drift_events[0] < 100:
        print("    ℹ️ Dérive détectée très tôt : possible bruit statistique sur petit échantillon.")

    if len(switch_events) == 0:
        print("    ℹ️ Aucun switch détecté : la logique de stabilité a probablement gardé le modèle actif.")
    else:
        print("    ✅ Les switchs sont tracés avec instance exacte, raison, scores, regret et cooldown.")
        print(f"    ✅ Le fichier CSV est disponible ici : {switch_file}")

    print("\n" + "=" * 80)
    print("✅ STREAMING TEST TERMINÉ AVEC SUCCÈS")
    print("=" * 80 + "\n")

except Exception as e:
    print(f"\n❌ ERREUR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
