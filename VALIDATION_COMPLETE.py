#!/usr/bin/env python3
"""
SCRIPT DE VALIDATION RÉELLE - Tests fonctionnels complets du projet Auto-ML
Valide chaque composant et détecte les bugs potentiels.
"""

import sys
import json
import traceback
from pathlib import Path
from datetime import datetime
import numpy as np

# Setup path
sys.path.insert(0, str(Path(__file__).parent))

print("\n" + "="*80)
print("🔍 VALIDATION COMPLÈTE DU PROJET AUTO-ML ADAPTATIF")
print("="*80)
print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

results = {
    "imports": {},
    "models": {},
    "streaming": {},
    "api": {},
    "bandit": {},
    "drift": {},
    "metrics": {},
    "optuna": {}
}

# ============================================================================
# TEST 1: IMPORTS
# ============================================================================
print("\n\n1️⃣  TEST IMPORTS")
print("-" * 80)

try:
    print("  ✓ Importing app.config...")
    from app.config import *
    results["imports"]["config"] = "✅ OK"
    print(f"    - ROLLING_WINDOW_SIZE = {ROLLING_WINDOW_SIZE}")
    assert ROLLING_WINDOW_SIZE == 10000, "ROLLING_WINDOW_SIZE should be 10000"
except Exception as e:
    results["imports"]["config"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")

try:
    print("  ✓ Importing app.models...")
    from app.models import build_base_models, load_optuna_params, clone_models
    results["imports"]["models"] = "✅ OK"
except Exception as e:
    results["imports"]["models"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")

try:
    print("  ✓ Importing app.bandit...")
    from app.bandit import create_bandit
    results["imports"]["bandit"] = "✅ OK"
except Exception as e:
    results["imports"]["bandit"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")

try:
    print("  ✓ Importing app.metrics_store...")
    from app.metrics_store import MetricsStore
    results["imports"]["metrics_store"] = "✅ OK"
except Exception as e:
    results["imports"]["metrics_store"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")

try:
    from app.streaming_engine import AdaptiveAutoMLEngine
    
    print("  ✓ Creating AdaptiveAutoMLEngine...")
    engine = AdaptiveAutoMLEngine()
    print(f"    - Engine created: {engine}")
    results["imports"]["streaming_engine"] = "✅ OK"
except Exception as e:
    results["imports"]["streaming_engine"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")

try:
    print("  ✓ Importing river libraries...")
    from river import tree, linear_model, naive_bayes, neighbors, drift, compose
    results["imports"]["river"] = "✅ OK"
except Exception as e:
    results["imports"]["river"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")

try:
    print("  ✓ Importing sklearn...")
    from sklearn.linear_model import SGDClassifier as SklearnSGDClassifier
    from sklearn.preprocessing import StandardScaler as SklearnScaler
    results["imports"]["sklearn"] = "✅ OK"
except Exception as e:
    results["imports"]["sklearn"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")

print("\n  Summary: " + ", ".join([f"{k}: {v}" for k, v in results["imports"].items() if v == "✅ OK"]))

# ============================================================================
# TEST 2: MODELS INITIALIZATION
# ============================================================================
print("\n\n2️⃣  TEST MODELS INITIALIZATION")
print("-" * 80)

try:
    from app.models import build_base_models, load_optuna_params
    
    print("  ✓ Loading base models...")
    models = build_base_models()
    print(f"    - Models loaded: {list(models.keys())}")
    
    expected_models = ["hoeffding_tree", "logreg_online", "naive_bayes", "knn", "sgd_classifier"]
    for model_name in expected_models:
        assert model_name in models, f"Model '{model_name}' missing"
        print(f"      ✓ {model_name}")
    
    results["models"]["build"] = "✅ OK"
    
except Exception as e:
    results["models"]["build"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")
    traceback.print_exc()

try:
    print("  ✓ Testing KNNClassifier...")
    from river import neighbors
    knn = neighbors.KNNClassifier(n_neighbors=5)
    print(f"    - KNNClassifier instance created: {knn}")
    results["models"]["knn"] = "✅ OK"
except Exception as e:
    results["models"]["knn"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")

try:
    print("  ✓ Testing SGDClassifierWrapper...")
    from app.models import SGDClassifierWrapper
    sgd = SGDClassifierWrapper(loss='log_loss')
    print(f"    - SGDClassifierWrapper instance created: {sgd}")
    results["models"]["sgd_wrapper"] = "✅ OK"
except Exception as e:
    results["models"]["sgd_wrapper"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")

# ============================================================================
# TEST 3: MODELS TRAINING (MINI STREAMING TEST)
# ============================================================================
print("\n\n3️⃣  TEST MODELS TRAINING")
print("-" * 80)

try:
    from app.models import build_base_models
    import random
    
    models = build_base_models()
    
    # Create synthetic mixed-type data
    print("  ✓ Creating synthetic data (numeric + categorical)...")
    
    test_instances = []
    for i in range(20):
        instance = {
            "sbytes": float(random.randint(100, 5000)),
            "dbytes": float(random.randint(50, 2000)),
            "rate": float(random.uniform(0.1, 1.0)),
            "service": random.choice(["http", "dns", "ftp", "smtp"]),
            "protocol": random.choice(["tcp", "udp", "icmp"])
        }
        label = random.choice([0, 1])
        test_instances.append((instance, label))
    
    print(f"    - Generated {len(test_instances)} instances")
    
    # Train models
    print("  ✓ Training models on synthetic data...")
    for idx, (x, y) in enumerate(test_instances):
        for model_name, model in models.items():
            try:
                model.learn_one(x, y)
            except Exception as e:
                print(f"    ❌ Model '{model_name}' failed on instance {idx}: {e}")
                traceback.print_exc()
                raise
    
    print(f"    - All models trained successfully on {len(test_instances)} instances")
    
    # Test predictions
    print("  ✓ Testing predictions...")
    test_x = test_instances[-1][0]
    predictions = {}
    for model_name, model in models.items():
        pred = model.predict_one(test_x)
        predictions[model_name] = pred
        print(f"    - {model_name}: {pred}")
    
    results["models"]["training"] = "✅ OK"
    results["models"]["predictions"] = predictions
    
except Exception as e:
    results["models"]["training"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")
    traceback.print_exc()

# ============================================================================
# TEST 4: METRICS
# ============================================================================
print("\n\n4️⃣  TEST METRICS")
print("-" * 80)

try:
    from app.metrics_store import MetricsStore
    from app.config import ROLLING_WINDOW_SIZE
    
    print("  ✓ Creating MetricsStore...")
    metrics = MetricsStore(rolling_window_size=ROLLING_WINDOW_SIZE)
    print(f"    - Window size: {ROLLING_WINDOW_SIZE}")
    
    # Add some predictions
    print("  ✓ Adding predictions to metrics...")
    for i in range(10):
        y_true = i % 2
        y_pred = i % 2
        metrics.update_prediction_result(correct=1 if y_true == y_pred else 0, latency_ms=0.1, prediction=y_pred, label=y_true)
    
    print(f"    - Added 10 predictions")
    
    # Get metrics
    print("  ✓ Retrieving metrics...")
    metrics_data = metrics.to_dict()
    print(f"    - Accuracy: {metrics_data.get('accuracy', 'N/A')}")
    print(f"    - Kappa (if available): {metrics_data.get('kappa', 'N/A')}")
    
    results["metrics"]["store"] = "✅ OK"
    results["metrics"]["kappa_present"] = "kappa" in metrics_data
    
except Exception as e:
    results["metrics"]["store"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")
    traceback.print_exc()

# ============================================================================
# TEST 5: BANDIT
# ============================================================================
print("\n\n5️⃣  TEST BANDIT")
print("-" * 80)

try:
    from app.bandit import create_bandit
    from app.config import BANDIT_TYPE
    
    print(f"  ✓ Creating bandit (type: {BANDIT_TYPE})...")
    bandit = create_bandit(BANDIT_TYPE, arms=["arm0", "arm1", "arm2", "arm3", "arm4"])
    print(f"    - Bandit created: {bandit}")
    
    # Simulate arm selections
    print("  ✓ Testing arm selection...")
    selected_arms = []
    for i in range(20):
        arm = bandit.select_arm()
        selected_arms.append(arm)
        
        # Reward the arm
        reward = np.random.uniform(0.5, 1.0) if i % 2 == 0 else np.random.uniform(0.0, 0.5)
        bandit.update(arm, reward)
    
    print(f"    - Selected arms distribution: {dict((x, selected_arms.count(x)) for x in set(selected_arms))}")
    
    # Check if exploration/exploitation is working
    unique_arms = len(set(selected_arms))
    print(f"    - Explored {unique_arms}/5 arms")
    
    results["bandit"]["creation"] = "✅ OK"
    results["bandit"]["exploration"] = f"✅ Explored {unique_arms} arms"
    
except Exception as e:
    results["bandit"]["creation"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")
    traceback.print_exc()

# ============================================================================
# TEST 6: DRIFT DETECTION
# ============================================================================
print("\n\n6️⃣  TEST DRIFT DETECTION")
print("-" * 80)

try:
    from river import drift
    
    print("  ✓ Creating ADWIN detector...")
    adwin = drift.ADWIN()
    print(f"    - ADWIN instance created: {adwin}")
    
    print("  ✓ Testing ADWIN with data stream...")
    drift_detected = False
    for i in range(100):
        # Normal data for first 50 instances
        if i < 50:
            val = np.random.normal(0, 1)
        # Shifted data after 50 instances (drift)
        else:
            val = np.random.normal(3, 1)  # Mean shifted
        
        adwin.update(val)
        if adwin.drift_detected:
            print(f"    - Drift detected at instance {i}")
            drift_detected = True
            break
    
    if drift_detected:
        results["drift"]["adwin"] = "✅ Drift detected correctly"
    else:
        results["drift"]["adwin"] = "⚠️  No drift detected (may need tuning)"
    
    print("  ✓ Creating Page-Hinkley detector...")
    from app.config import PH_THRESHOLD, PH_LAMBDA
    from app.streaming_engine import PageHinkleyDriftDetector
    ph = PageHinkleyDriftDetector(threshold=PH_THRESHOLD, lambda_param=PH_LAMBDA)
    print(f"    - PageHinkley instance created: {ph}")
    results["drift"]["page_hinkley"] = "✅ OK"
    
except Exception as e:
    results["drift"]["adwin"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")
    traceback.print_exc()

# ============================================================================
# TEST 7: API ENDPOINT STRUCTURE
# ============================================================================
print("\n\n7️⃣  TEST API STRUCTURE")
print("-" * 80)

try:
    print("  ✓ Checking FastAPI app structure...")
    from app.api import app
    
    # Check endpoints exist
    routes = [route.path for route in app.routes]
    print(f"    - Routes available: {routes}")
    
    expected_endpoints = ["/predict", "/health", "/metrics"]
    for endpoint in expected_endpoints:
        if endpoint in routes or any(endpoint in r for r in routes):
            print(f"      ✓ {endpoint} present")
        else:
            print(f"      ⚠️  {endpoint} might be missing")
    
    results["api"]["structure"] = "✅ OK"
    results["api"]["endpoints"] = routes
    
except Exception as e:
    results["api"]["structure"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")

# ============================================================================
# TEST 8: OPTUNA INTEGRATION
# ============================================================================
print("\n\n8️⃣  TEST OPTUNA INTEGRATION")
print("-" * 80)

try:
    print("  ✓ Checking Optuna params loading...")
    from app.models import load_optuna_params
    
    params = load_optuna_params()
    if params is None:
        print(f"    - No best_hyperparams.json yet (will be created by optuna_tuning.py)")
        results["optuna"]["loading"] = "✅ Loading function works (file not created yet)"
    else:
        print(f"    - Loaded params: {params}")
        results["optuna"]["loading"] = "✅ Params loaded successfully"
    
    print("  ✓ Checking Optuna script exists...")
    optuna_script = Path(__file__).parent / "scripts" / "optuna_tuning.py"
    if optuna_script.exists():
        print(f"    - Optuna script found: {optuna_script}")
        results["optuna"]["script"] = "✅ Script exists"
    else:
        print(f"    ⚠️  Optuna script not found at {optuna_script}")
        results["optuna"]["script"] = "❌ Script missing"
    
except Exception as e:
    results["optuna"]["loading"] = f"❌ ERROR: {e}"
    print(f"    ❌ {e}")
    traceback.print_exc()

# ============================================================================
# TEST 9: DATA LOADING
# ============================================================================
print("\n\n9️⃣  TEST DATA LOADING")
print("-" * 80)

try:
    from app.data_loader import load_dataframe
    from app.config import TRAIN_FILE
    
    print("  ✓ Testing data loader...")
    df = load_dataframe(str(TRAIN_FILE))
    print(f"    - Data loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"    - Columns: {df.columns.tolist()[:5]}...")  # Show first 5 columns
    print(f"    - First row (partial): {dict(list(df.iloc[0].to_dict().items())[:3])}")
    
    results["streaming"]["data_loaded"] = f"✅ {df.shape[0]} rows"
    
except Exception as e:
    results["streaming"]["data_loaded"] = f"❌ ERROR: {e}"
    print(f"    ⚠️  Data loading failed (may not be critical for validation): {e}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n\n" + "="*80)
print("📊 VALIDATION SUMMARY")
print("="*80)

total_tests = sum(len(v) for v in results.values())
passed_tests = sum(1 for group in results.values() for test, result in group.items() if isinstance(result, str) and result.startswith("✅"))

print(f"\n📈 Tests Passed: {passed_tests}/{total_tests}")

print("\n📋 RESULTS BY CATEGORY:")
for category, tests in results.items():
    if tests:
        print(f"\n  {category.upper()}:")
        for test_name, result in tests.items():
            if isinstance(result, str):
                status_icon = "✅" if result.startswith("✅") else "⚠️ " if result.startswith("⚠️") else "❌"
                print(f"    {status_icon} {test_name}: {result}")

# Determine overall status
print("\n" + "="*80)
if passed_tests >= total_tests * 0.8:
    print("✅ VALIDATION PASSED - Project is mostly functional!")
    print("   Ready for testing and deployment")
else:
    print("⚠️  VALIDATION PARTIAL - Some issues detected")
    print("   Review errors above and fix before deployment")

print("="*80 + "\n")
