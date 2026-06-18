"""
Check data leakage and evaluation order (predict -> metrics update -> learn).

Usage:
  python -m scripts.check_leakage
"""

from __future__ import annotations

import sys
from typing import Any, Callable

from app.config import TEST_FILE, TARGET_COL, DROP_COLS
from app.data_loader import load_dataframe, split_features_target, dataframe_to_stream
from app.streaming_engine import AdaptiveAutoMLEngine


def _fail(msg: str) -> None:
    print(f"[LEAKAGE CHECK] FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def _ok(msg: str) -> None:
    print(f"[LEAKAGE CHECK] OK: {msg}")


def check_feature_columns() -> None:
    df = load_dataframe(str(TEST_FILE))
    X, y = split_features_target(df)

    # 1) label not in X
    if TARGET_COL in X.columns:
        _fail(f"'{TARGET_COL}' is present in features X.")
    _ok(f"'{TARGET_COL}' is not present in X.")

    # 2) attack_cat not in X for binary target
    if "attack_cat" in X.columns:
        _fail("'attack_cat' is present in features X (should be dropped).")
    _ok("'attack_cat' is not present in X.")

    # 3) generic checks for derived target columns
    forbidden = set([TARGET_COL, "attack_cat"])
    forbidden |= {c for c in X.columns if str(c).strip().lower() in {"label", "target", "y"}}
    forbidden |= {c for c in X.columns if "label" in str(c).strip().lower()}
    forbidden |= {c for c in X.columns if "target" in str(c).strip().lower()}

    if forbidden:
        # Only fail if any forbidden column is actually in X (some sets above can be empty)
        bad = [c for c in X.columns if c in forbidden]
        if bad:
            _fail(f"Forbidden/target-like columns found in X: {bad}")
    _ok("No obvious target-like columns found in X.")

    # 4) sanity: ensure we dropped configured DROP_COLS
    for c in DROP_COLS:
        if c in X.columns:
            _fail(f"Configured drop column '{c}' is still present in X.")
    _ok("Configured DROP_COLS are not present in X.")

    # 5) label distribution is not degenerate
    unique_y = set(map(int, y.unique()))
    if len(unique_y) < 2:
        _fail(f"Target '{TARGET_COL}' has <2 unique values in TEST_FILE: {sorted(unique_y)}")
    _ok(f"Target has {len(unique_y)} unique values: {sorted(unique_y)[:10]}")

    # 6) warn if the dataset is label-sorted at the beginning (can yield perfect accuracy early)
    first_n = 6000
    prefix_unique = set(map(int, y.head(first_n).unique()))
    if len(prefix_unique) < 2:
        print(
            f"[LEAKAGE CHECK] WARN: first {first_n} rows contain a single class {sorted(prefix_unique)} "
            "(this can create accuracy==1.0 early without leakage)."
        )


def check_order_predict_then_learn() -> None:
    """
    Runtime check: wrap predict_one / learn_one of all models and ensure that:
    - all predict_one calls happen before any learn_one call during engine.process_instance
    """
    engine = AdaptiveAutoMLEngine()

    call_log: list[tuple[str, str]] = []  # (phase, model_name)
    learn_seen = False

    def wrap_predict(model_name: str, fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def _inner(x):
            nonlocal learn_seen
            if learn_seen:
                _fail(f"predict_one called after learn_one started (model={model_name})")
            call_log.append(("predict", model_name))
            return fn(x)

        return _inner

    def wrap_learn(model_name: str, fn: Callable[[Any, Any], Any]) -> Callable[[Any, Any], Any]:
        def _inner(x, y):
            nonlocal learn_seen
            learn_seen = True
            call_log.append(("learn", model_name))
            return fn(x, y)

        return _inner

    # monkeypatch models
    for name, model in engine.models.items():
        if hasattr(model, "predict_one"):
            model.predict_one = wrap_predict(name, model.predict_one)  # type: ignore[attr-defined]
        if hasattr(model, "learn_one"):
            model.learn_one = wrap_learn(name, model.learn_one)  # type: ignore[attr-defined]

    # run on a single instance
    df = load_dataframe(str(TEST_FILE))
    stream = dataframe_to_stream(df)
    x0, y0 = next(stream)
    engine.process_instance(x0, y0)

    # Ensure at least one predict and one learn happened
    if not any(p == "predict" for p, _ in call_log):
        _fail("No predict_one call recorded.")
    if not any(p == "learn" for p, _ in call_log):
        _fail("No learn_one call recorded.")

    # Ensure ordering: all predicts must be before first learn
    first_learn_idx = next(i for i, (p, _) in enumerate(call_log) if p == "learn")
    if any(p == "predict" for p, _ in call_log[first_learn_idx + 1 :]):
        _fail("At least one predict_one occurred after learning started.")

    _ok("Runtime order check passed: predict_one happens before learn_one in process_instance.")


def main() -> None:
    check_feature_columns()
    check_order_predict_then_learn()
    print("[LEAKAGE CHECK] All checks passed.")


if __name__ == "__main__":
    main()

