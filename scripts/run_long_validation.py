"""
Long validation run to verify:
- no leakage symptoms (perfect accuracy),
- shadow scores per model evolve,
- regret-based switching triggers when justified,
- drift detection is not artificially forced.

Usage:
  python -m scripts.run_long_validation --n 20000 --print-every 1000
"""

from __future__ import annotations

import argparse
import sys

from app.config import TEST_FILE
from app.data_loader import load_dataframe, dataframe_to_stream
from app.streaming_engine import AdaptiveAutoMLEngine


def _fail(msg: str) -> None:
    print(f"[VALIDATION] FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--print-every", type=int, default=1000)
    parser.add_argument("--no-shuffle", action="store_true", help="Keep dataset order (may be label-sorted).")
    args = parser.parse_args()

    df = load_dataframe(str(TEST_FILE))
    if not args.no_shuffle:
        # For validation, we want a non-degenerate stream (both labels appear early).
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    stream = dataframe_to_stream(df)

    engine = AdaptiveAutoMLEngine()

    # Track if shadow scores change and if at least 2 models became active
    active_models_seen = set()
    last_shadow_snapshot = None
    shadow_changed_count = 0
    labels_seen = set()

    for i, (x, y) in enumerate(stream, start=1):
        if i > args.n:
            break

        out = engine.process_instance(x, y)
        metrics = out["metrics"]
        labels_seen.add(int(y))

        active = out["current_model_name"]
        active_models_seen.add(active)

        # Track shadow rolling accuracies
        shadow = metrics.get("model_rolling_accuracy", {})
        shadow_tuple = tuple(sorted((k, round(float(v), 6)) for k, v in shadow.items()))
        if last_shadow_snapshot is not None and shadow_tuple != last_shadow_snapshot:
            shadow_changed_count += 1
        last_shadow_snapshot = shadow_tuple

        if args.print_every and i % args.print_every == 0:
            best_model = None
            best_score = -1.0
            for name, score in shadow.items():
                s = float(score)
                if s > best_score:
                    best_score = s
                    best_model = name
            active_score = float(shadow.get(active, 0.0))
            regret = float(out.get("regret", 0.0))

            print("=" * 70)
            print(f"instances={metrics['global_seen']}")
            print(f"active_model={active}  active_score={active_score:.4f}")
            print(f"best_model={best_model}  best_score={best_score:.4f}  regret={regret:.4f}")
            print(f"model_switches={metrics['model_switches']}  drift_count={metrics['drift_count']}")
            print(f"global_accuracy={metrics['global_accuracy']:.4f}  rolling_accuracy={metrics['rolling_accuracy']:.4f}")
            print(f"last_switch_reason={metrics.get('last_switch_reason')}")

        # Hard symptom check during run:
        # - perfect accuracy is suspicious ONLY if we've seen >=2 classes in the stream prefix
        if metrics["global_seen"] >= 5000 and float(metrics["global_accuracy"]) == 1.0 and len(labels_seen) >= 2:
            _fail("Accuracy == 1.0 after 5000 instances while >=2 classes were seen (suspect leakage / eval ordering).")
        if metrics["global_seen"] == 5000 and float(metrics["global_accuracy"]) == 1.0 and len(labels_seen) < 2:
            print("[VALIDATION] WARN: accuracy==1.0 at 5000 instances but only one class seen so far (dataset order).")

    # Final validations
    final = engine.metrics.to_dict()
    shadow = final.get("model_rolling_accuracy", {})

    if not shadow:
        _fail("Shadow scores are empty (model_rolling_accuracy missing).")

    if len(shadow.keys()) < 2:
        _fail("Shadow scores exist for <2 models (only one model updated).")

    if shadow_changed_count == 0:
        _fail("Shadow scores never changed (model_rolling_accuracy static).")

    # If regret is high but still no switch after enough samples -> fail
    active = final.get("current_model_name")
    active_score = float(shadow.get(active, 0.0)) if active else 0.0
    best_score = max(float(v) for v in shadow.values())
    regret = best_score - active_score

    if final["global_seen"] >= 10000 and final["model_switches"] == 0 and regret > 0.02:
        _fail(f"model_switches==0 after 10000 instances while regret={regret:.4f} > 0.02")

    if len(active_models_seen) < 2 and final["global_seen"] >= 10000:
        _fail("Only one active model was used during run (expected >=2 over 10k instances).")

    print("[VALIDATION] PASS")
    print(f"total_predictions={final['global_seen']}")
    print(f"model_switches={final['model_switches']} (expected ~5..50 over 10k..20k)")
    print(f"drift_count={final['drift_count']} (expected ~0..10)")
    print(f"global_accuracy={final['global_accuracy']:.4f} rolling_accuracy={final['rolling_accuracy']:.4f}")
    print(f"active_models_seen={sorted(str(model) for model in active_models_seen if model is not None)}")
    print(f"model_rolling_accuracy={shadow}")
    print(f"last_regret={final.get('last_regret', 0.0):.4f}")
    print(f"last_switch_reason={final.get('last_switch_reason')}")


if __name__ == "__main__":
    main()
