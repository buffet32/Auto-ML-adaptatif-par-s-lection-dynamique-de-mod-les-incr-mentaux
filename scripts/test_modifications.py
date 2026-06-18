#!/usr/bin/env python3
"""
Script de test pour valider les modifications du projet Auto-ML.
"""

import sys
from pathlib import Path

# Ajouter le répertoire parent à sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

def test_imports():
    """Test que tous les modules s'importent correctement."""
    print("=" * 60)
    print("Test 1: Imports")
    print("=" * 60)
    
    try:
        from app.config import (
            EPSILON, ROLLING_WINDOW_SIZE, PH_THRESHOLD, PH_LAMBDA,
            SEASONALITY_WINDOW, BANDIT_TYPE, UCB1_C
        )
        print("✓ Config imports OK")
        print(f"  - ROLLING_WINDOW_SIZE: {ROLLING_WINDOW_SIZE}")
        print(f"  - PH_THRESHOLD: {PH_THRESHOLD}")
        print(f"  - BANDIT_TYPE: {BANDIT_TYPE}")
        
        from app.models import build_base_models, clone_models, SGDClassifierWrapper
        print("✓ Models imports OK")
        
        from app.bandit import EpsilonGreedyBandit, UCB1Bandit, create_bandit
        print("✓ Bandit imports OK (UCB1 added)")
        
        from app.metrics_store import MetricsStore
        print("✓ MetricsStore imports OK (Kappa metrics added)")
        
        from app.streaming_engine import (
            AdaptiveAutoMLEngine, PageHinkleyDriftDetector, SeasonalityDetector
        )
        print("✓ StreamingEngine imports OK (Page-Hinkley + Seasonality added)")
        
        from app.api import app
        print("✓ API imports OK")
        
        return True
    except Exception as e:
        print(f"✗ Import error: {e}")
        return False


def test_models():
    """Test que les nouveaux modèles sont disponibles."""
    print("\n" + "=" * 60)
    print("Test 2: Modèles")
    print("=" * 60)
    
    try:
        from app.models import build_base_models
        models = build_base_models()
        
        expected_models = [
            "hoeffding_tree",
            "logreg_online",
            "naive_bayes",
            "knn_adwin",
            "sgd_classifier"
        ]
        
        for model in expected_models:
            if model in models:
                print(f"✓ {model} found")
            else:
                print(f"✗ {model} NOT found")
                return False
        
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_bandit():
    """Test les bandit implementations."""
    print("\n" + "=" * 60)
    print("Test 3: Bandit (UCB1 & Epsilon-Greedy)")
    print("=" * 60)
    
    try:
        from app.bandit import EpsilonGreedyBandit, UCB1Bandit, create_bandit
        
        arms = ["arm1", "arm2", "arm3"]
        
        # Test Epsilon-Greedy
        bandit_eg = create_bandit("epsilon-greedy", arms=arms, epsilon=0.1)
        print(f"✓ Epsilon-Greedy created: {type(bandit_eg).__name__}")
        
        # Test UCB1
        bandit_ucb = create_bandit("ucb1", arms=arms, c=2.0)
        print(f"✓ UCB1 created: {type(bandit_ucb).__name__}")
        
        # Test selection & update
        for _ in range(5):
            arm = bandit_ucb.select_arm()
            bandit_ucb.update(arm, 1)
        
        print(f"✓ UCB1 selection & update OK")
        print(f"  - Bandit values: {dict(bandit_ucb.values)}")
        
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_metrics():
    """Test les métriques (accuracy, Kappa, etc.)."""
    print("\n" + "=" * 60)
    print("Test 4: Métriques (Accuracy + Kappa)")
    print("=" * 60)
    
    try:
        from app.metrics_store import MetricsStore
        
        metrics = MetricsStore(rolling_window_size=100)
        
        # Simuler 10 prédictions
        for i in range(10):
            correct = 1 if i % 2 == 0 else 0
            metrics.update_prediction_result(
                correct=correct,
                latency_ms=1.5,
                prediction=i % 2,
                label=i % 2
            )
        
        metrics_dict = metrics.to_dict()
        
        print(f"✓ MetricsStore OK")
        print(f"  - Global accuracy: {metrics_dict['global_accuracy']:.4f}")
        print(f"  - Rolling accuracy: {metrics_dict['rolling_accuracy']:.4f}")
        print(f"  - Global Kappa: {metrics_dict['global_kappa']:.4f}")
        print(f"  - Rolling Kappa: {metrics_dict['rolling_kappa']:.4f}")
        
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_drift_detectors():
    """Test les détecteurs de dérive."""
    print("\n" + "=" * 60)
    print("Test 5: Détecteurs de Dérive (ADWIN + Page-Hinkley)")
    print("=" * 60)
    
    try:
        from app.streaming_engine import PageHinkleyDriftDetector, SeasonalityDetector
        
        # Test Page-Hinkley
        ph = PageHinkleyDriftDetector(threshold=5.0, lambda_param=0.5)
        
        # Simuler une séquence sans dérive
        for _ in range(10):
            ph.update(1)
        
        print(f"✓ Page-Hinkley created")
        print(f"  - Drift detected (initial): {ph.drift_detected}")
        
        # Test Seasonality
        seasonality = SeasonalityDetector(window_size=100, variance_ratio=2.5)
        
        for i in range(100):
            seasonality.update(1 if i % 10 < 5 else 0)
        
        print(f"✓ SeasonalityDetector created")
        print(f"  - Seasonality detected: {seasonality.seasonality_detected}")
        
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_api():
    """Test l'API FastAPI."""
    print("\n" + "=" * 60)
    print("Test 6: API FastAPI")
    print("=" * 60)
    
    try:
        from fastapi.testclient import TestClient
        from app.api import app
        
        client = TestClient(app)
        
        # Test root endpoint
        response = client.get("/")
        assert response.status_code == 200, f"Expected 200, got {response.status_code}"
        print(f"✓ GET / OK")
        
        # Test health endpoint
        response = client.get("/health")
        assert response.status_code == 200
        print(f"✓ GET /health OK")
        
        # Test predict endpoint
        test_features = {
            "proto": 6,
            "state": "ACC",
            "dur": 0.5,
            "sbytes": 1024,
            "dbytes": 512,
            "sttl": 64
        }
        
        response = client.post("/predict", json={"features": test_features})
        assert response.status_code == 200, f"Expected 200, got {response.status_code}"
        data = response.json()
        assert "prediction" in data
        assert "model_used" in data
        assert "confidence" in data
        print(f"✓ POST /predict OK")
        print(f"  - Prediction: {data['prediction']}")
        print(f"  - Model used: {data['model_used']}")
        
        # Test metrics endpoint
        response = client.get("/metrics_json")
        assert response.status_code == 200
        data = response.json()
        assert "global_metrics" in data
        assert "model_stats" in data
        print(f"✓ GET /metrics_json OK")
        
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Exécute tous les tests."""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║  Auto-ML Project Validation Tests                         ║")
    print("╚" + "=" * 58 + "╝")
    
    results = {
        "Imports": test_imports(),
        "Modèles": test_models(),
        "Bandit": test_bandit(),
        "Métriques": test_metrics(),
        "Détecteurs": test_drift_detectors(),
        "API": test_api(),
    }
    
    print("\n" + "=" * 60)
    print("Résumé des Tests")
    print("=" * 60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status} - {test_name}")
    
    print("\n" + "=" * 60)
    print(f"Résultat: {passed}/{total} tests passed")
    print("=" * 60)
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
