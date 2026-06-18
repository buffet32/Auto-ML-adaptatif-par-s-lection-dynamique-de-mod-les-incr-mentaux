import argparse
import json
import os
import time
import urllib.error
import urllib.request


def _try_api_stream(args):
    api_url = os.getenv("AUTO_ML_API_URL", "http://localhost:8000").rstrip("/")
    payload = {
        "n_instances": args.n_instances,
        "delay": args.delay,
        "dataset": args.dataset,
        "reset": True,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{api_url}/stream/start",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            result = json.loads(response.read().decode("utf-8"))
        print(f"Streaming demarre dans FastAPI: {api_url}")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return True
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return False


def main():
    parser = argparse.ArgumentParser(description="Run standalone streaming debug loop.")
    parser.add_argument("--delay", type=float, default=float(os.getenv("STREAM_DELAY", "0.0")), help="Delay between instances in seconds.")
    parser.add_argument("--n-instances", type=int, default=1000, help="Maximum number of instances to process.")
    parser.add_argument("--dataset", choices=["train", "test"], default="train", help="Dataset used when FastAPI is available.")
    parser.add_argument("--local", action="store_true", help="Force local standalone mode instead of FastAPI.")
    args = parser.parse_args()

    if not args.local and _try_api_stream(args):
        return

    print("API FastAPI indisponible ou --local actif: streaming local hors Grafana.")

    from app.config import TEST_FILE
    from app.data_loader import load_dataframe, dataframe_to_stream
    from app.streaming_engine import AdaptiveAutoMLEngine

    df_test = load_dataframe(TEST_FILE)
    stream = dataframe_to_stream(df_test)

    engine = AdaptiveAutoMLEngine()

    for i, (x, y) in enumerate(stream, start=1):
        if i > args.n_instances:
            break

        result = engine.process_instance(x, y)

        if i % 500 == 0:
            metrics = result["metrics"]
            print("=" * 60)
            print(f"Instances vues         : {metrics['global_seen']}")
            print(f"Accuracy globale       : {metrics['global_accuracy']:.4f}")
            print(f"Accuracy glissante     : {metrics['rolling_accuracy']:.4f}")
            print(f"Modèle actif           : {metrics['current_model_name']}")
            print(f"Switches               : {metrics['model_switches']}")
            print(f"Drifts détectées       : {metrics['drift_count']}")
            print(f"Latence moyenne (ms)   : {metrics['avg_latency_ms']:.4f}")
            print(f"CPU (%)                : {metrics['cpu_percent']}")
            print(f"RAM (%)                : {metrics['ram_percent']}")

        if args.delay > 0:
            time.sleep(args.delay)


if __name__ == "__main__":
    # NOTE:
    # Par défaut ce script délègue à FastAPI pour alimenter Prometheus/Grafana.
    # Utiliser --local uniquement pour du debug standalone hors dashboard.
    main()
