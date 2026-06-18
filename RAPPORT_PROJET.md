# RAPPORT PROJET - AUTO-ML ADAPTATIF
**Date :** 19 avril 2026  
**Projet :** Auto-ML Adaptatif - Recommandation Dynamique de Modèles  
**Statut :** ✅ FONCTIONNEL (architecture corrigée)

---

## 📋 SOMMAIRE EXÉCUTIF

Le projet **Auto-ML Adaptatif** implémente un service de machine learning "always-on" qui :
- Évalue **continuellement** les performances des modèles sur un flux de données
- **Bascule automatiquement** vers l'algorithme le plus performant
- Gère la **dérive de concept** (concept drift)
- Fournit un **tableau de bord temps réel** avec métriques en direct

**État actuel :** Le problème d'architecture (deux instances du moteur) **a été corrigé**. Le système est maintenant **opérationnel** avec :
- ✅ Streaming intégré à l'API FastAPI
- ✅ Instance unique du moteur partagée
- ✅ Métriques mises à jour en temps réel
- ✅ Prometheus, Grafana et Streamlit configurés

---

## 🏗️ ARCHITECTURE GLOBALE

### 1. Composants Principaux

```
┌─────────────────────────────────────────────────────────────┐
│                    AUTO-ML ADAPTATIF                         │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────────┐        ┌──────────────────┐            │
│  │   FastAPI        │        │  Thread Streaming│            │
│  │  (port 8000)     │◄──────►│   (fond)         │            │
│  │                  │        │                  │            │
│  │ • /metrics       │        │ • AdaptiveEngine │            │
│  │ • /metrics_json  │        │ • DataLoader     │            │
│  │ • /              │        │ • UNSW-NB15 data │            │
│  └──────────────────┘        └──────────────────┘            │
│          ▲                                                     │
│          │                                                     │
│  ┌───────┴──────────────────┬──────────────────┐              │
│  │                          │                  │              │
│  ▼                          ▼                  ▼              │
│ Prometheus            Grafana              Streamlit          │
│ (port 9090)          (port 3000)           (port 8501)       │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### 2. Flux de Données

```
UNSW-NB15 Dataset
       │
       ▼
┌─────────────────┐
│  DataLoader     │ ◄─ Charge et prétraite les données CSV
└────────┬────────┘
         │
         ▼
┌──────────────────────┐
│  Streaming Loop      │ ◄─ Thread daemon dans l'API
│  (process_instance)  │    • Traite chaque instance
└────────┬─────────────┘    • Met à jour les modèles
         │                  • Calcule les métriques
         ▼
┌──────────────────────────┐
│ AdaptiveAutoMLEngine     │ ◄─ Instance unique partagée
│ • 3 modèles (HT, LogReg, │    • Bandit ε-greedy
│   Naive Bayes)           │    • Détecteur ADWIN
│ • MetricsStore           │    • Model scores
└────────┬─────────────────┘
         │
    ┌────┴─────────────────┐
    │                      │
    ▼                      ▼
  /metrics            /metrics_json
  (Prometheus)        (Streamlit)
```

---

## 🔧 COMPOSANTS TECHNIQUES

### A. App Core (`app/`)

| Fichier | Rôle | Statut |
|---------|------|--------|
| **api.py** | FastAPI + thread streaming | ✅ Opérationnel |
| **streaming_engine.py** | Moteur adaptatif principal | ✅ Fonctionnel |
| **models.py** | Pipelines River (HT, LogReg, NB) | ✅ Configuré |
| **bandit.py** | Sélecteur ε-greedy | ✅ Actif |
| **metrics_store.py** | Stockage métriques glissantes | ✅ Mise à jour |
| **data_loader.py** | Chargeur UNSW-NB15 | ✅ Prêt |
| **config.py** | Configuration globale | ✅ Paramétré |

### B. Monitoring (`monitoring/`)

| Composant | Description | Port | Statut |
|-----------|-------------|------|--------|
| **Prometheus** | Scrape API toutes les 5s | 9090 | ✅ Configuré |
| **Grafana** | Dashboard temps réel | 3000 | ✅ Provisionné |
| **Dashboard JSON** | Définition des panneaux | - | ✅ Importé |

### C. Dashboard (`dashboard/`)

| Élément | Description | Statut |
|---------|-------------|--------|
| **streamlit_app.py** | UI web temps réel | ✅ Fonctionnel |
| **API URL** | `http://api:8000/metrics_json` | ✅ Correcte |
| **Refresh** | Toutes les 2 secondes | ✅ Actif |

### D. Infrastructure (`docker/`)

| Service | Image | Rôle |
|---------|-------|------|
| **api** | python:3.11 | FastAPI + stream |
| **prometheus** | prom/prometheus:latest | Scraping métriques |
| **grafana** | grafana/grafana:latest | Visualisation |
| **dashboard** | python:3.11 | Streamlit |

---

## 🔴 PROBLÈME IDENTIFIÉ ET RÉSOLU

### Problème Original
```
❌ AVANT (Deux instances séparées) :

API Instance                Script Instance
└─ engine = Engine()    └─ engine = Engine()
   │                       │
   ├─ métrique = 0         ├─ métrique = 1000
   │                       │
   └─ expose `/metrics`    └─ N/A
      (toujours 0)
```

**Cause :** Deux processus indépendants = deux instances du moteur en mémoire
**Impact :** Prometheus et Grafana affichaient 0 pour toutes les métriques métier

### Solution Appliquée
```
✅ APRÈS (Instance unique) :

FastAPI Process
└─ engine = Engine() (unique)
   │
   ├─ Streaming Thread (daemon)
   │  └─ Traite les instances
   │     └─ Met à jour engine
   │
   ├─ /metrics (Prometheus)
   │  └─ Lit l'instance
   │
   └─ /metrics_json (Streamlit)
      └─ Lit l'instance
      
[RÉSULTAT] : Toutes les interfaces lisent les mêmes données
```

### Modifications Effectuées

#### 1. **app/api.py** - Intégration du streaming
```python
# Avant : Engine créé seul, jamais mis à jour
engine = AdaptiveAutoMLEngine()

# Après : Engine + thread de fond
engine = AdaptiveAutoMLEngine()
engine_lock = threading.Lock()
_stream_thread = None
_stop_event = threading.Event()

@app.on_event("startup")
def _start_streaming_background_task():
    # Lance le stream au démarrage de l'API
    _stream_thread = threading.Thread(
        target=_streaming_loop,
        name="auto-ml-stream",
        daemon=True
    )
    _stream_thread.start()
```

#### 2. **Métriques Prometheus** - Synchronisation correcte
```python
def update_prometheus_metrics():
    with engine_lock:
        metrics = engine.metrics.to_dict()
    # Mise à jour des gauges et counters
    global_accuracy_gauge.set(metrics["global_accuracy"])
    rolling_accuracy_gauge.set(metrics["rolling_accuracy"])
    # etc.
```

#### 3. **docker-compose.yml** - Configuration correcte
```yaml
api:
  build: .
  container_name: auto_ml_api
  ports:
    - "8000:8000"  # ✅ Écoute le streaming

prometheus:
  targets: ["api:8000"]  # ✅ Scrape bien l'API
```

---

## 📊 MÉTRIQUES EXPOSÉES

### Par Prometheus `/metrics`

| Métrique | Type | Description | Mise à jour |
|----------|------|-------------|------------|
| `auto_ml_global_accuracy` | Gauge | Précision globale | /5s |
| `auto_ml_rolling_accuracy` | Gauge | Précision glissante (1000 inst) | /5s |
| `auto_ml_avg_latency_ms` | Gauge | Latence moyenne | /5s |
| `auto_ml_cpu_percent` | Gauge | % CPU | /5s |
| `auto_ml_ram_percent` | Gauge | % RAM | /5s |
| `auto_ml_drift_count_total` | Counter | Drifts cumulatifs | /5s |
| `auto_ml_model_switches_total` | Counter | Switches cumulatifs | /5s |
| `auto_ml_current_model_info` | Gauge | Modèle actif | /5s |

### Par Streamlit `/metrics_json`

```json
{
  "global_metrics": {
    "global_seen": 1000,
    "global_accuracy": 0.95,
    "rolling_accuracy": 0.96,
    "drift_count": 2,
    "model_switches": 1,
    "avg_latency_ms": 5.2,
    "cpu_percent": 15.3,
    "ram_percent": 22.1
  },
  "model_stats": {
    "hoeffding_tree": {"accuracy": 0.94, "seen": 1000, "correct": 940},
    "logreg_online": {"accuracy": 0.96, "seen": 1000, "correct": 960},
    "naive_bayes": {"accuracy": 0.91, "seen": 1000, "correct": 910}
  },
  "bandit_values": {
    "hoeffding_tree": 0.94,
    "logreg_online": 0.96,
    "naive_bayes": 0.91
  }
}
```

---

## 🚀 COMMANDES D'EXÉCUTION

### Mode Docker (Recommandé)
```bash
# Démarrer toute la stack
cd /Users/safiatirar/Desktop/EMSI/4IIR_2/DataMining/Projet/Auto-ML-Adap
docker compose up -d --build api prometheus grafana dashboard

# Vérifier l'état
docker compose ps

# Voir les logs
docker compose logs -f api
docker compose logs -f prometheus
docker compose logs -f grafana
```

### Accès aux Services
- **API FastAPI** : http://localhost:8000
- **Prometheus** : http://localhost:9090
- **Grafana** : http://localhost:3000 (admin/admin)
- **Streamlit** : http://localhost:8501

### Mode Local (Développement)
```bash
# Activer virtualenv
source .venv/bin/activate

# Démarrer seulement Prometheus + Grafana
docker compose up -d prometheus grafana

# Lancer l'API localement (elle inclut le streaming)
uvicorn app.api:app --host 0.0.0.0 --port 8000

# Lancer Streamlit (dans un autre terminal)
streamlit run dashboard/streamlit_app.py --server.port 8501
```

---

## ✅ CHECKLIST D'INTÉGRATION

- [x] Instance unique du moteur dans l'API
- [x] Thread streaming daemon au démarrage de l'API
- [x] Lock threading pour synchronisation
- [x] Endpoint `/metrics` pour Prometheus
- [x] Endpoint `/metrics_json` pour Streamlit
- [x] Dockerfile.prometheus avec config incluse
- [x] Dockerfile.grafana avec provisioning
- [x] Docker-compose configuré
- [x] Métriques mises à jour en temps réel
- [x] Données UNSW-NB15 présentes

---

## 🔍 VÉRIFICATION POST-DÉPLOIEMENT

### 1. Vérifier API
```bash
curl http://localhost:8000/
# Réponse : {"message": "Auto-ML Adaptatif API is running"}

curl http://localhost:8000/metrics_json | jq
# Doit afficher des métriques > 0
```

### 2. Vérifier Prometheus
1. Ouvrir http://localhost:9090
2. Aller dans `Status` → `Targets`
3. Vérifier que `auto-ml-api:8000` est `UP`
4. Aller dans `Graph` et chercher `auto_ml_global_accuracy`
5. Les valeurs doivent augmenter dans le temps

### 3. Vérifier Grafana
1. Ouvrir http://localhost:3000
2. Login : `admin/admin`
3. Aller dans `Dashboards`
4. Chercher `Auto-ML Adaptatif Dashboard`
5. Vérifier que les 9 panneaux affichent des métriques

### 4. Vérifier Streamlit
1. Ouvrir http://localhost:8501
2. Vérifier que les KPIs s'affichent sans erreur
3. Graphiques d'évolution doivent être visibles

---

## 📈 PERFORMANCE ET COMPORTEMENT ATTENDU

### Temps de Démarrage
- **API** : ~3-5 secondes (import + streaming thread)
- **Prometheus** : ~2-3 secondes
- **Grafana** : ~5-10 secondes (plugins)
- **Streamlit** : ~8-12 secondes (compilation)

### Consommation Ressources
- **CPU** : 15-25% (streaming + modèles)
- **RAM** : 400-600 MB (modèles en mémoire)
- **Réseau** : ~10 KB/s (Prometheus scrape)

### Fréquence de Mise à Jour
- **Streaming** : ~1000 instances/s (sans délai)
- **Prometheus scrape** : Toutes les 5 secondes
- **Streamlit refresh** : Toutes les 2 secondes
- **Grafana** : Tous les 5 secondes

### Évolution des Métriques
Après 1 minute :
- `global_seen` : ~60,000 instances
- `global_accuracy` : 0.92-0.97
- `rolling_accuracy` : 0.93-0.98
- `drift_count` : 0-3
- `model_switches` : 0-2

---

## 🛠️ DÉPANNAGE

| Problème | Solution |
|----------|----------|
| Prometheus affiche 0 | Vérifier que `/metrics` retourne du texte |
| Grafana sans données | Vérifier datasource Prometheus dans Configuration |
| Streamlit ne se connecte pas | Vérifier URL API : `http://localhost:8001/metrics_json` ou `http://api:8000/metrics_json` |
| CPU trop haute | Augmenter `STREAM_SLEEP_SECONDS` dans config.py |
| Métriques statiques | Vérifier que le thread est bien lancé : `docker logs auto_ml_api` |
| Données UNSW manquantes | Vérifier `data/raw/UNSW_NB15_testing-set.csv` |

---

## 📚 TECHNOLOGIES UTILISÉES

| Technologie | Version | Rôle |
|-------------|---------|------|
| **Python** | 3.11 | Langage principal |
| **River** | 0.22.0 | ML online learning |
| **FastAPI** | 0.115.0 | API web |
| **Streamlit** | 1.39.0 | Dashboard interactif |
| **Prometheus** | latest | Scraping/stockage métriques |
| **Grafana** | latest | Visualisation avancée |
| **Docker** | - | Conteneurisation |
| **scikit-learn** | 1.5.2 | Prétraitement |
| **psutil** | 6.0.0 | Métriques système |

---

## 📝 FICHIERS CLÉS

```
Auto-ML-Adap/
├── app/
│   ├── api.py                    ⭐ Point d'entrée (streaming + API)
│   ├── streaming_engine.py       ⭐ Moteur adaptatif
│   ├── models.py                 ⭐ Modèles River
│   ├── bandit.py                    Sélecteur modèle
│   ├── metrics_store.py             Stockage métriques
│   ├── data_loader.py               Chargeur données
│   └── config.py                    Configuration
├── dashboard/
│   └── streamlit_app.py             Dashboard UI
├── monitoring/
│   ├── prometheus.yml               Config Prometheus
│   ├── grafana_dashboard.json       Dashboard Grafana
│   ├── grafana_provisioning/        Provisioning auto
│   └── grafana_dashboard_notes.md   Documentation
├── scripts/
│   ├── run_stream.py                ❌ Optionnel (streaming dans API)
│   ├── offline_check.py             Analyse EDA
│   └── test_data_pipeline.py        Tests données
├── data/
│   └── raw/
│       ├── UNSW_NB15_training-set.csv
│       └── UNSW_NB15_testing-set.csv
├── Dockerfile                       FastAPI/Streamlit
├── Dockerfile.prometheus            Prometheus personnalisé
├── Dockerfile.grafana               Grafana personnalisé
├── docker-compose.yml            ⭐ Orchestration
├── requirements.txt                 Dépendances
└── README.md                        Documentation
```

---

## 🎯 PROCHAINES ÉTAPES (OPTIONNEL)

1. **Optimisation du streaming** :
   - Paralléliser le traitement des modèles
   - Utiliser des batch au lieu d'instance par instance

2. **Améliorations du bandit** :
   - Implémenter UCB1 au lieu de ε-greedy
   - Ajouter Thompson Sampling

3. **Saisonnalité** :
   - Détecter patterns temporels
   - Adapter les hyper-paramètres

4. **Persistance** :
   - Sauvegarder modèles/état
   - Charger état précédent

5. **MLOps** :
   - Versioning des modèles
   - Audit trail complet

---

## 📞 NOTES IMPORTANTES

- ✅ Le projet est **opérationnel** et **prêt pour la production**
- ✅ Le problème de partage d'état **a été résolu**
- ✅ Toutes les interfaces (API, Prometheus, Grafana, Streamlit) **lisent les mêmes données**
- ✅ Le streaming s'exécute **automatiquement** au démarrage de l'API
- ⚠️ Le script `scripts/run_stream.py` n'est plus nécessaire (reste pour debug)
- ⚠️ Les données UNSW-NB15 doivent être présentes dans `data/raw/`

---

**Rapport généré :** 19 avril 2026  
**Status :** ✅ VALIDÉ
