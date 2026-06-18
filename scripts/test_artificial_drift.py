import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

from app.config import TRAIN_FILE, TARGET_COL
from app.data_loader import load_dataframe, split_features_target
from app.streaming_engine import AdaptiveAutoMLEngine


def _build_two_phase_stream(
    df: pd.DataFrame,
    phase_size: int,
    phase1_label: int,
    phase2_label: int,
    perturb_factor: float,
):
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found.")

    phase1_pool = df[df[TARGET_COL].astype(int) == phase1_label].copy()
    phase2_pool = df[df[TARGET_COL].astype(int) == phase2_label].copy()

    if phase1_pool.empty or phase2_pool.empty:
        raise ValueError("Artificial drift scenario needs both selected label classes.")

    phase1 = phase1_pool.head(phase_size).copy()
    phase2 = phase2_pool.head(phase_size).copy()

    if len(phase1) < phase_size or len(phase2) < phase_size:
        phase_size = min(len(phase1), len(phase2))
        phase1 = phase1.head(phase_size).copy()
        phase2 = phase2.head(phase_size).copy()

    X_phase1, _ = split_features_target(phase1)
    X_phase2, _ = split_features_target(phase2)
    numeric_cols = X_phase2.select_dtypes(include=["number", "bool"]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col in phase2.columns]

    # Perturbation volontaire des features, sans modifier les labels:
    # les lignes de phase 2 sont déplacées vers le profil numérique médian
    # de la phase 1, puis légèrement amplifiées. C'est volontairement
    # synthétique pour tester la chaîne de drift, pas pour modéliser un réseau réel.
    for col in numeric_cols:
        phase1_series = pd.to_numeric(X_phase1[col], errors="coerce")
        phase2_series = pd.to_numeric(phase2[col], errors="coerce")
        if phase1_series.notna().any() and phase2_series.notna().any():
            normal_median = phase1_series.median()
            attack_spread = phase2_series.std()
            if pd.isna(attack_spread):
                attack_spread = 0.0
            phase2[col] = normal_median + (attack_spread * 0.01 * perturb_factor)

    return pd.concat([phase1, phase2], ignore_index=True), phase_size, numeric_cols


def _write_events(path: Path, events: list[dict]):
    path.parent.mkdir(exist_ok=True)
    fieldnames = [
        "event_type",
        "instance",
        "drift_instance",
        "active_model",
        "rolling_accuracy",
        "global_accuracy",
        "model_switches",
        "drift_count",
        "from_model",
        "to_model",
        "reason",
        "soft_reset",
        "active_model_before_reset",
        "active_model_after_reset",
        "reset_type",
        "reset_actions",
        "adwin_detected",
        "page_hinkley_detected",
    ]

    with open(path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(events)


def main():
    parser = argparse.ArgumentParser(
        description="Functional artificial drift scenario for ADWIN/Page-Hinkley."
    )
    parser.add_argument("--phase-size", type=int, default=1000)
    parser.add_argument("--phase1-label", type=int, choices=[0, 1], default=1)
    parser.add_argument("--phase2-label", type=int, choices=[0, 1], default=0)
    parser.add_argument("--perturb-factor", type=float, default=8.0)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--dataset", type=Path, default=TRAIN_FILE)
    args = parser.parse_args()

    df = load_dataframe(str(args.dataset))
    stream_df, phase_size, perturbed_cols = _build_two_phase_stream(
        df=df,
        phase_size=args.phase_size,
        phase1_label=args.phase1_label,
        phase2_label=args.phase2_label,
        perturb_factor=args.perturb_factor,
    )

    X, y = split_features_target(stream_df)
    engine = AdaptiveAutoMLEngine()

    events = []
    drift_instances = []
    switch_events = []
    first_drift_instance = None
    previous_model = None

    print("=" * 80)
    print("SCENARIO DRIFT ARTIFICIEL UNSW-NB15")
    print("=" * 80)
    print(f"Dataset: {args.dataset}")
    print(f"Phase 1: {phase_size} instances label={args.phase1_label}, distribution stable")
    print(f"Phase 2: {phase_size} instances label={args.phase2_label}, features perturbees")
    print(f"Perturb factor: {args.perturb_factor}")
    print(f"Perturbed numeric columns: {perturbed_cols}")
    print("Note: scenario fonctionnel, pas une simulation reseau parfaitement realiste.")

    for idx in range(len(X)):
        instance = idx + 1
        result = engine.process_instance(X.iloc[idx].to_dict(), int(y.iloc[idx]))
        metrics = result["metrics"]
        active_model = result.get("chosen_model")

        if previous_model is not None and active_model != previous_model:
            event = {
                "event_type": "switch",
                "instance": instance,
                "drift_instance": "",
                "active_model": active_model,
                "rolling_accuracy": metrics["rolling_accuracy"],
                "global_accuracy": metrics["global_accuracy"],
                "model_switches": metrics["model_switches"],
                "drift_count": metrics["drift_count"],
                "from_model": previous_model,
                "to_model": active_model,
                "reason": result.get("last_switch_reason"),
                "soft_reset": False,
                "active_model_before_reset": "",
                "active_model_after_reset": "",
                "reset_type": "",
                "reset_actions": "",
                "adwin_detected": result.get("adwin_detected"),
                "page_hinkley_detected": result.get("page_hinkley_detected"),
            }
            events.append(event)
            switch_events.append(event)

        if result.get("drift_detected"):
            reset_info = result.get("reset_info") or {}
            if first_drift_instance is None:
                first_drift_instance = instance
            drift_instances.append(instance)
            event = {
                "event_type": "drift",
                "instance": instance,
                "drift_instance": instance,
                "active_model": active_model,
                "rolling_accuracy": metrics["rolling_accuracy"],
                "global_accuracy": metrics["global_accuracy"],
                "model_switches": metrics["model_switches"],
                "drift_count": metrics["drift_count"],
                "from_model": "",
                "to_model": "",
                "reason": reset_info.get("reset_reason") or result.get("last_switch_reason"),
                "soft_reset": reset_info.get("reset_applied", False),
                "active_model_before_reset": reset_info.get("active_model_before_reset"),
                "active_model_after_reset": reset_info.get("active_model_after_reset"),
                "reset_type": reset_info.get("reset_type"),
                "reset_actions": "|".join(reset_info.get("reset_actions", [])),
                "adwin_detected": result.get("adwin_detected"),
                "page_hinkley_detected": result.get("page_hinkley_detected"),
            }
            events.append(event)
            print(
                f"DRIFT instance={instance} | active_model={active_model} | "
                f"rolling_accuracy={metrics['rolling_accuracy']:.4f} | "
                f"drift_count={metrics['drift_count']} | soft_reset={event['soft_reset']}"
            )

        if instance % args.print_every == 0 or instance in {phase_size, phase_size + 1}:
            print(
                f"{instance:5}/{len(X)} | active_model={active_model:16} | "
                f"rolling_accuracy={metrics['rolling_accuracy']:.4f} | "
                f"switches={metrics['model_switches']} | drift_count={metrics['drift_count']}"
            )

        previous_model = active_model

    output_path = Path("outputs") / "artificial_drift_events.csv"
    _write_events(output_path, events)

    final_metrics = engine.metrics.to_dict()
    summary = {
        "instances": final_metrics["global_seen"],
        "active_model": final_metrics["current_model_name"],
        "rolling_accuracy": final_metrics["rolling_accuracy"],
        "model_switches": final_metrics["model_switches"],
        "drift_count": final_metrics["drift_count"],
        "first_drift_instance": first_drift_instance,
        "drift_instances": drift_instances,
        "switch_instances": [event["instance"] for event in switch_events],
        "events_csv": str(output_path),
    }

    print("=" * 80)
    print("RESUME DRIFT ARTIFICIEL")
    print("=" * 80)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if final_metrics["drift_count"] == 0:
        print("Aucun drift detecte: augmenter --phase-size ou --perturb-factor.")
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
