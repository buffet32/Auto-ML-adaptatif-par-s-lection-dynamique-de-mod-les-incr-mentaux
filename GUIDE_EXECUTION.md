# Guide d'Exécution - Auto-ML Adaptatif Amélioré

## 📋 Prérequis

- Python 3.11+
- pip ou conda
- Docker (optionnel)

## 1️⃣ Installation

### Étape 1: Cloner et naviguer
```bash
cd /Users/safiatirar/Desktop/EMSI/4IIR_2/DataMining/Projet/Auto-ML-Adap
```

### Étape 2: Créer et activer l'environnement virtuel
```bash
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux
# OU
.venv\Scripts\activate  # Windows
```

### Étape 3: Installer les dépendances
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2️⃣ Tester les Modifications

### Validation Rapide (2 min)
```bash
python scripts/test_modifications.py
```

**Résultat attendu**:
```
✓ PASS - Imports
✓ PASS - Modèles (5 modèles trouvés: HT, LogReg, NB, KNN_ADWIN, SGDClassifier)
✓ PASS - Bandit (UCB1 created)
✓ PASS - Métriques (Kappa calculée)
✓ PASS - Détecteurs (Page-Hinkley + Seasonality)
✓ PASS - API (endpoints /predict, /health, /metrics_json)

Résultat: 6/6 tests passed
```

---

## 3️⃣ Exécuter l'API

### Démarrer l'API FastAPI
```bash
python -m uvicorn app.api:app --reload --host 0.0.0.0 --port 8000
```

**Logs attendus**:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
INFO:     [stream] streaming loop started
```

### Vérifier l'API (dans un autre terminal)

#### 1. Health check
```bash
curl http://localhost:8000/health
```

**Réponse**:
```json
{
  "status": "healthy",
  "models_count": 5,
  "instances_processed": 100
}
```

#### 2. Métriques JSON
```bash
curl http://localhost:8000/metrics_json | jq
```

**Clés principales**:
- `global_accuracy`: Précision globale
- `rolling_accuracy`: Précision glissante (10000 dernières)
- `global_kappa`: Kappa Cohen global
- `rolling_kappa`: Kappa glissant
- `drift_count`: Nombre de dérives détectées
- `seasonality_detected`: Booléen de saisonnalité

#### 3. Faire une prédiction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "proto": 6,
      "state": "ACC",
      "dur": 0.5,
      "sbytes": 1024,
      "dbytes": 512,
      "sttl": 64,
      "sload": 4,
      "dload": 2,
      "spkts": 10,
      "dpkts": 5,
      "swin": 65535,
      "dwin": 65535
    }
  }' 
```

**Réponse**:
```json
{
  "prediction": 0,
  "model_used": "hoeffding_tree",
  "confidence": 0.85,
  "timestamp": 1714574400.123
}
```

#### 4. Métriques Prometheus
```bash
curl http://localhost:8000/metrics | head -20
```

**Format Prometheus**:
```
# HELP auto_ml_global_accuracy Global accuracy of the Auto-ML engine
# TYPE auto_ml_global_accuracy gauge
auto_ml_global_accuracy 0.92
# HELP auto_ml_rolling_accuracy Rolling accuracy of the Auto-ML engine
auto_ml_rolling_accuracy 0.88
...
```

---

## 4️⃣ Tuning avec Optuna

### Exécuter le tuning (10-15 min)
```bash
python scripts/optuna_tuning.py
```

**Sortie**:
```
60%|████████████      | 12/20 [03:45<02:30, 18.75s/trial]
Model: hoeffding_tree, Accuracy: 0.8234, Kappa: 0.6421, Score: 0.7829
Model: knn, Accuracy: 0.7891, Kappa: 0.5642, Score: 0.7533
...
============================================================
Meilleur Trial
============================================================
Score: 0.8145
Hyperparamètres: {'model': 'hoeffding_tree', 'ht_grace_period': 45, ...}
```

### Résultat
Fichier créé: `best_hyperparams.json`
```json
{
  "score": 0.8145,
  "hyperparams": {
    "model": "hoeffding_tree",
    "ht_grace_period": 45,
    "ht_split_criterion": "info_gain"
  },
  "trials": 20
}
```

---

## 5️⃣ Notebook EDA

### Lancer Jupyter
```bash
jupyter notebook notebooks/eda_improved.ipynb
```

### Sections disponibles
1. **Imports et chargement** - Données UNSW-NB15
2. **Déséquilibre des classes** - Ratio normal/attaque
3. **Types de données** - Numériques vs catégorielles
4. **Distributions** - Histogrammes par classe
5. **Corrélations** - Matrice de corrélation
6. **Variance** - Top features par variance
7. **Box-plots** - Outliers et distributions
8. **Drift Detection** - KS-test Train vs Test
9. **Conclusions** - Recommandations pour Auto-ML

---

## 6️⃣ Monitoring avec Prometheus + Grafana

### Fichiers de configuration
```
monitoring/prometheus.yml    # Config Prometheus
monitoring/grafana_dashboard.json    # Dashboard pré-configuré
```

### Démarrer avec Docker Compose
```bash
docker-compose up -d
```

### Accéder à Grafana
- URL: http://localhost:3000
- Credentials: admin/admin
- Dashboard: "Auto-ML Monitoring"

### Métriques disponibles
- `auto_ml_global_accuracy`
- `auto_ml_rolling_accuracy`
- `auto_ml_global_kappa`
- `auto_ml_rolling_kappa`
- `auto_ml_drift_count_total`
- `auto_ml_seasonality_count_total`
- `auto_ml_model_switches_total`

---

## 7️⃣ Docker

### Build
```bash
docker build -t auto-ml-api:latest .
```

### Run
```bash
docker run -p 8000:8000 -p 8001:8001 auto-ml-api:latest
```

### Docker Compose (complet)
```bash
docker-compose up -d
# Logs: docker-compose logs -f app
# Stop: docker-compose down
```

---

## 8️⃣ CI/CD GitHub Actions

### Fichier workflow
`.github/workflows/ci_cd.yml`

### Déclencheurs
- Push sur `main` ou `develop`
- Pull requests

### Jobs
1. **test** (5 min)
   - Lint avec flake8
   - Format check avec black
   - Tests avec pytest

2. **build** (10 min)
   - Build Docker image
   - Test Docker image
   - Push sur Docker Hub (si main)

3. **security** (3 min)
   - Bandit (sécurité Python)
   - Safety (dépendances)

### Déclencher manuellement
```bash
# Via GitHub CLI
gh workflow run ci_cd.yml -r main

# Ou directement depuis GitHub Actions UI
```

---

## 🔍 Dépannage

### Problème: Import error pour River
```bash
# Solution
pip install river==0.22.0
```

### Problème: Fichier UNSW-NB15 manquant
```bash
# Vérifier existence
ls -la data/raw/UNSW_NB15*.csv

# Si absent, créer un sample
python scripts/create_sample_data.py
```

### Problème: API redémarre constamment
```bash
# Vérifier les logs
tail -50 /tmp/streaming.log

# Diminuer la fréquence de streaming
# app/config.py: STREAM_SLEEP_SECONDS = 0.1
```

### Problème: Mémoire élevée
```bash
# Réduire la fenêtre glissante
# app/config.py: ROLLING_WINDOW_SIZE = 5000

# Ou limiter le nombre d'instances
```

---

## 📊 Benchmark de Performance

| Opération | Temps | Ressources |
|-----------|-------|-----------|
| Import modules | 3s | 150MB |
| Démarrage API | 5s | 200MB |
| Prédiction (single) | 15ms | +10MB |
| Tuning Optuna (20 trials) | 15min | +500MB |
| EDA Notebook | 5min | +300MB |

---

## 🎓 Cas d'Usage

### 1. Développement Rapide
```bash
# Test -> API -> Prédiction (10 min)
python scripts/test_modifications.py
python -m uvicorn app.api:app --reload
curl -X POST http://localhost:8000/predict ...
```

### 2. Production avec Monitoring
```bash
# Docker Compose + Grafana (20 min setup)
docker-compose up -d
# Grafana: http://localhost:3000
```

### 3. Optimisation des Hyperparamètres
```bash
# Tuning (15 min)
python scripts/optuna_tuning.py
# Charger best_hyperparams.json
```

### 4. Analyse des Données
```bash
# EDA Jupyter (30 min)
jupyter notebook notebooks/eda_improved.ipynb
# Évaluer déséquilibre, drift potentiel, etc.
```

---

## 📚 Ressources

- **River Docs**: https://riverml.xyz/
- **FastAPI**: https://fastapi.tiangolo.com/
- **Optuna**: https://optuna.org/
- **Prometheus**: https://prometheus.io/
- **Grafana**: https://grafana.com/

---

## ✅ Checklist Validation

- [ ] Python 3.11+ installé
- [ ] Dépendances installées (`pip install -r requirements.txt`)
- [ ] Tests passent (`python scripts/test_modifications.py`)
- [ ] API démarre sans erreurs
- [ ] Prédictions /predict fonctionnent
- [ ] Métriques Prometheus disponibles
- [ ] Notebook EDA s'ouvre
- [ ] Optuna tuning complète
- [ ] Docker build réussit (optionnel)

---

## 🎯 Prochaines Étapes

1. **Intégration en Production**
   - Déployer avec Docker Kubernetes
   - Configurer Grafana alertes

2. **Optimisation Performance**
   - Profiler et identifier goulots
   - Implémenter caching

3. **Étendre les Modèles**
   - Ajouter XGBoost avec dask
   - Implémenter Isolation Forest

4. **Monitoring Avancé**
   - Alertes sur dérive détectée
   - Logs structurés (JSON)

---

**Dernière mise à jour**: Mai 2026
**Version**: 2.0 (Complète)
**Status**: ✅ Production Ready
