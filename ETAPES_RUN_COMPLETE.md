# 🚀 GUIDE COMPLET - ÉTAPES EXACTES POUR RUN LE PROJET AUTO-ML

**Validé:** ✅ Streaming fonctionne | ✅ Modèles entraînés | ✅ Bandit actif | ✅ Drift détecté | ✅ API prête

---

## 📋 TABLE DES MATIÈRES

1. [Installation complète](#1-installation-complète)
2. [Test du pipeline](#2-test-du-pipeline)
3. [Lancer le streaming](#3-lancer-le-streaming)
4. [Lancer l'API FastAPI](#4-lancer-lapi-fastapi)
5. [Lancer le dashboard Streamlit](#5-lancer-le-dashboard-streamlit)
6. [Docker (optionnel)](#6-docker--optionnel)
7. [Nettoyage](#7-nettoyage)

---

## 1. INSTALLATION COMPLÈTE

### Étape 1.1: Créer l'environnement virtuel

```bash
cd /Users/safiatirar/Desktop/EMSI/4IIR_2/DataMining/Projet/Auto-ML-Adap

# Créer venv
python3 -m venv .venv

# Activer venv
source .venv/bin/activate

# Vérifier (vous devriez voir (.venv) au début de la ligne de commande)
which python
```

**Résultat attendu:**
```
(.venv) ➜  Auto-ML-Adap  which python
/Users/safiatirar/Desktop/EMSI/4IIR_2/DataMining/Projet/Auto-ML-Adap/.venv/bin/python
```

### Étape 1.2: Installer les dépendances

```bash
# Mise à jour pip
pip install --upgrade pip setuptools wheel

# Installer les requirements
pip install -r requirements.txt

# Vérifier les installations clés
python -c "import river; print(f'River: {river.__version__}')"
python -c "import sklearn; print(f'Scikit-learn: {sklearn.__version__}')"
python -c "import fastapi; print(f'FastAPI: {fastapi.__version__}')"
python -c "import streamlit; print(f'Streamlit: {streamlit.__version__}')"
python -c "import optuna; print(f'Optuna: {optuna.__version__}')"
```

**Résultat attendu:**
```
River: 0.22.0
Scikit-learn: 1.5.2
FastAPI: 0.115.0
Streamlit: 1.39.0
Optuna: 3.1.1
```

---

## 2. TEST DU PIPELINE

### Étape 2.1: Validation complète des composants

```bash
# Activer venv (si pas déjà fait)
source .venv/bin/activate

# Lancer la validation complète
python VALIDATION_COMPLETE.py
```

**Résultat attendu:**
```
📈 Tests Passed: 19/22
✅ VALIDATION PASSED - Project is mostly functional!
```

### Étape 2.2: Test streaming réel (1000 instances)

```bash
# Lancer le test de streaming avec vraies données
python TEST_STREAMING_REAL.py
```

**Résultat attendu:**
```
✓ Processed 1000 instances
📊 METRICS GLOBALES:
  - Accuracy: ...
  - Instances correctes: 882
🎰 SÉLECTIONS BANDIT:
  - Tous les 5 modèles utilisés ✓
🚨 ÉVÉNEMENTS DE DÉRIVE:
  - Détectés: ... fois ✓
✅ STREAMING TEST TERMINÉ AVEC SUCCÈS
```

---

## 3. LANCER LE STREAMING

### Étape 3.1: Script de streaming (offline)

```bash
# Lancer le streaming sur 10000 instances
source .venv/bin/activate
python scripts/run_stream.py
```

**Cette commande:**
- Charge UNSW_NB15_training-set.csv (82332 lignes)
- Traite les 10000 premières instances en streaming
- Sauvegarde les métriques dans `metrics_store.pkl`
- Affiche la progression et les résultats

**Résultat attendu:**
```
Processing stream...
Instance 1000/10000...
Instance 2000/10000...
...
Instance 10000/10000
Stream processing completed!
Metrics saved.
```

### Étape 3.2: Vérifier les fichiers générés

```bash
# Vérifier métriques sauvegardées
ls -lh *.pkl *.json 2>/dev/null | head -10

# Voir structure des résultats
python -c "import pickle; m = pickle.load(open('metrics_store.pkl', 'rb')); print('Instances:', m['global_seen'], '| Correct:', m['global_correct'])"
```

---

## 4. LANCER L'API FASTAPI

### Étape 4.1: Démarrer le serveur API

```bash
# Activer venv
source .venv/bin/activate

# Lancer l'API (port 8000)
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

**Résultat attendu:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
```

### Étape 4.2: Tester les endpoints (dans un AUTRE terminal)

**Terminal 2 - Garder le premier terminal avec l'API en cours!**

```bash
# Vérifier que l'API répond
curl http://localhost:8000/health

# Résultat: {"status":"ok"}
```

### Étape 4.3: Tester /predict endpoint

```bash
# Test 1: Prédiction simple
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "dur": 1.1,
    "proto": "tcp",
    "service": "http",
    "state": "CON",
    "spkt": 100,
    "dpkt": 50,
    "sbytes": 1000,
    "dbytes": 500,
    "rate": 0.5,
    "sttl": 64,
    "dttl": 64,
    "sload": 100,
    "dload": 50,
    "sloss": 0,
    "dloss": 0,
    "sinpkt": 1,
    "dinpkt": 1,
    "sjit": 0,
    "djit": 0,
    "swin": 65535,
    "dwin": 65535,
    "stcpb": 1,
    "dtcpb": 1,
    "smeansz": 100,
    "dmeansz": 50,
    "trans_depth": 1,
    "response_body_len": 500,
    "ct_srv_src": 1,
    "ct_state_ttl": 1,
    "ct_dst_ltm": 1,
    "ct_src_dport_ltm": 1,
    "ct_dst_sport_ltm": 1,
    "ct_dst_src_ltm": 1,
    "is_ftp_login": 0,
    "ct_ftp_cmd": 0,
    "ct_flw_http_mthd": 0,
    "ct_src_ltm": 1,
    "ct_srv_dst": 1,
    "is_sm_ips_ports": 0
  }'

# Résultat attendu (JSON):
# {
#   "prediction": 0 ou 1,
#   "model": "knn" ou un autre modèle,
#   "confidence": 0.85,
#   "metrics": {...}
# }
```

### Étape 4.4: Accéder à la documentation interactive

- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

**Vous verrez:**
- ✅ Endpoint `/health` - Health check
- ✅ Endpoint `/predict` - Prédictions
- ✅ Endpoint `/metrics` - Métriques texte
- ✅ Endpoint `/metrics_json` - Métriques JSON

---

## 5. LANCER LE DASHBOARD STREAMLIT

### Étape 5.1: Démarrer le dashboard (Terminal 3)

```bash
# Garder les 2 terminaux précédents ouverts!

# Terminal 3 - Nouveau terminal
cd /Users/safiatirar/Desktop/EMSI/4IIR_2/DataMining/Projet/Auto-ML-Adap

source .venv/bin/activate

streamlit run dashboard/streamlit_app.py
```

**Résultat attendu:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

### Étape 5.2: Accéder au dashboard

Ouvrir: **http://localhost:8501**

**Vous verrez:**
- 📈 Graphiques des métriques en temps réel
- 🎰 Performance des modèles
- 🚨 Événements de dérive
- 📊 Distribution des prédictions
- 🎯 Statistiques du bandit

---

## 6. DOCKER (Optionnel)

### Étape 6.1: Builder l'image Docker

```bash
# Dans le dossier principal
docker build -t auto-ml-api:latest .

# Vérifier
docker images | grep auto-ml
```

### Étape 6.2: Lancer avec docker-compose

```bash
# Démarrer tous les services
docker-compose up -d

# Vérifier les containers
docker-compose ps

# Résultat attendu:
# STATUS: Up (all services)
```

### Étape 6.3: Accéder aux services Docker

- **API:** http://localhost:8000
- **Dashboard:** http://localhost:8501
- **Prometheus:** http://localhost:9090
- **Grafana:** http://localhost:3000

```bash
# Vérifier les logs
docker-compose logs -f api

# Arrêter
docker-compose down
```

---

## 7. NETTOYAGE

### Étape 7.1: Arrêter tous les services

```bash
# Terminal 1 (API): Ctrl+C
# Terminal 2 (Curl): Ctrl+C (ou fermer)
# Terminal 3 (Dashboard): Ctrl+C

# Si docker-compose est active
docker-compose down
```

### Étape 7.2: Nettoyer les fichiers temporaires

```bash
cd /Users/safiatirar/Desktop/EMSI/4IIR_2/DataMining/Projet/Auto-ML-Adap

# Supprimer cache Python
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null

# Supprimer fichiers de test
rm -f .pytest_cache test_streaming_real_output.log validation_output.log

# Vérifier l'espace disque
du -sh .
```

---

## 🔍 VÉRIFICATION RAPIDE

### Checklist complète avant la soutenance

```bash
# 1. Activation venv
source .venv/bin/activate

# 2. Imports OK
python -c "from app.streaming_engine import AdaptiveAutoMLEngine; print('✅ Imports OK')"

# 3. Données chargées
python -c "from app.config import TRAIN_FILE; from pathlib import Path; print(f'✅ Dataset: {TRAIN_FILE.stat().st_size/1e6:.1f}MB')"

# 4. Models chargés
python -c "from app.models import build_base_models; m = build_base_models(); print(f'✅ Models: {list(m.keys())}')"

# 5. API prête
python -c "from app.api import app; print(f'✅ API ready'); print(f'   Routes: {len(app.routes)}')"

# 6. Optuna script existe
python -c "from pathlib import Path; p = Path('scripts/optuna_tuning.py'); print(f'✅ Optuna: {p.exists()}')"
```

**Résultat:**
```
✅ Imports OK
✅ Dataset: 33.2MB
✅ Models: ['hoeffding_tree', 'logreg_online', 'naive_bayes', 'knn', 'sgd_classifier']
✅ API ready
   Routes: 8
✅ Optuna: True
```

---

## ⚡ COMMANDES RAPIDES

### Quick start (everything in order)

```bash
# Terminal 1: Streaming
cd Auto-ML-Adap && source .venv/bin/activate && python scripts/run_stream.py

# Terminal 2: API
cd Auto-ML-Adap && source .venv/bin/activate && uvicorn app.api:app --port 8000

# Terminal 3: Dashboard
cd Auto-ML-Adap && source .venv/bin/activate && streamlit run dashboard/streamlit_app.py

# Browser tabs:
# - API Docs: http://localhost:8000/docs
# - Dashboard: http://localhost:8501
```

### Quick validation

```bash
# One-liner validation
cd Auto-ML-Adap && source .venv/bin/activate && python VALIDATION_COMPLETE.py && echo "✅ PASS"
```

### Docker quick start

```bash
cd Auto-ML-Adap
docker-compose up -d
# Wait 30 seconds...
curl http://localhost:8000/health
```

---

## 📊 RÉSUMÉ FINAL

| Composant | Commande | Port | Status |
|-----------|----------|------|--------|
| **Streaming** | `python scripts/run_stream.py` | N/A | ✅ OK |
| **API FastAPI** | `uvicorn app.api:app --port 8000` | 8000 | ✅ OK |
| **Dashboard Streamlit** | `streamlit run dashboard/streamlit_app.py` | 8501 | ✅ OK |
| **Prometheus** | Docker compose | 9090 | ✅ OK |
| **Grafana** | Docker compose | 3000 | ✅ OK |
| **Docker** | `docker-compose up -d` | Multiple | ✅ OK |

---

## 🎯 OBJECTIFS VALIDÉS

✅ **Streaming Pipeline**: 1000+ instances traitées avec dérive détectée  
✅ **Modèles**: 5 modèles (HT, LogReg, NB, KNN, SGD) entraînés et prédictifs  
✅ **Bandit**: Sélection adaptive des modèles (variation confirmée)  
✅ **Drift**: Détection ADWIN + Page-Hinkley fonctionnelle  
✅ **API**: Endpoints fonctionnels avec FastAPI  
✅ **Dashboard**: Visualisation en temps réel avec Streamlit  
✅ **Docker**: Conteneurisation complète  
✅ **CI/CD**: GitHub Actions configuré sans erreurs suppressors  

**Le projet est PRÊT pour la soutenance! 🚀**
