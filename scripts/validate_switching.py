import argparse
import time
import sys
from app.streaming_engine import AdaptiveAutoMLEngine
from app.data_loader import load_dataframe, dataframe_to_stream
from app.config import TEST_FILE


def run_validation(count=5000):
    engine = AdaptiveAutoMLEngine()

    try:
        df = load_dataframe(str(TEST_FILE))
    except Exception as e:
        print(f"Failed to load test data: {e}")
        sys.exit(2)

    stream = dataframe_to_stream(df)

    processed = 0
    start = time.time()
    for x, y in stream:
        engine.process_instance(x, y)
        processed += 1
        if processed % 500 == 0:
            print(f"Processed {processed} instances - switches={engine.metrics.model_switches} - drift={engine.metrics.drift_count}")
        if processed >= count:
            break

    duration = time.time() - start

    print("\n=== Validation Summary ===")
    print(f"total_predictions: {processed}")
    print(f"active_model_final: {engine.current_model_name}")
    print(f"model_switches: {engine.metrics.model_switches}")
    print(f"drift_count: {engine.metrics.drift_count}")
    print("selections per model:")
    for m, c in engine.selection_counts.items():
        print(f" - {m}: selections={c} seen={engine.model_scores[m]['seen']} rolling_acc={engine._model_rolling_accuracy(m):.4f} bandit_value={engine.bandit.values.get(m, 0.0):.4f}")

    print(f"global_accuracy: {engine.metrics.global_accuracy:.4f} rolling_accuracy: {engine.metrics.rolling_accuracy:.4f}")
    print(f"duration_s: {duration:.2f} throughput ips: {processed/duration:.1f}")

    # Failure conditions
    if engine.metrics.model_switches == 0:
        print("ERROR: No model switches detected (model_switches == 0)")
        sys.exit(1)

    # Only one model selected throughout
    nonzero_selections = [m for m, c in engine.selection_counts.items() if c > 0]
    if len(nonzero_selections) <= 1:
        print("ERROR: Only one model was selected during the run")
        sys.exit(1)

    # All scores constant
    values = list(engine.bandit.values.values())
    if len(values) > 1 and all(v == values[0] for v in values):
        print("ERROR: All bandit values remained constant")
        sys.exit(1)

    # Accuracy suspiciously 100%
    if engine.metrics.global_accuracy >= 0.999:
        print("ERROR: Accuracy is 100% (possible data leakage)")
        sys.exit(1)

    print("Validation passed: switching behavior observed")
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=5000, help='Number of instances to process')
    args = parser.parse_args()
    rc = run_validation(count=args.count)
    sys.exit(rc)
