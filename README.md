# Auto-ML adaptatif par sélection dynamique de modèles incrémentaux

Ce projet implémente un moteur de sélection dynamique de modèles incrémentaux sur un flux UNSW-NB15. Il ne s'agit pas d'un AutoML complet qui cherche automatiquement toute l'architecture d'apprentissage : l'objectif réel est de comparer plusieurs modèles online en shadow, choisir un modèle actif, détecter des dérives, et exposer les métriques via une API et du monitoring.

## Objectif

Le flux de données est traité instance par instance. Tous les modèles candidats prédisent et apprennent en continu, mais un seul modèle est considéré comme actif pour la prédiction officielle. Un bandit multi-bras propose des candidats, puis un filtre de stabilité décide si le modèle actif peut changer.

Le projet couvre :
- streaming avec `river` ;
- modèles incrémentaux : Hoeffding Tree, régression logistique online, Naive Bayes, k-NN, variante `knn_adwin`, wrapper `SGDClassifier` ;
- bandit `ucb1` ou `epsilon_greedy` ;
- détection de dérive ADWIN + Page-Hinkley ;
- métriques accuracy globale/rolling, Kappa, latence, CPU/RAM ;
- API FastAPI, endpoint Prometheus, dashboard Grafana ;
- Docker Compose ;
- tuning offline avec Optuna.

## Architecture

- `app/streaming_engine.py` : moteur principal, évaluation shadow, sélection active, drift et apprentissage online.
- `app/bandit.py` : bandits UCB1 et epsilon-greedy.
- `app/models.py` : construction des modèles incrémentaux.
- `app/metrics_store.py` : métriques globales, rolling, par modèle, drift, switches et ressources système.
- `app/api.py` : endpoints FastAPI et exposition Prometheus.
- `app/data_loader.py` : chargement UNSW-NB15 et conversion en flux.
- `scripts/run_stream.py` : exécution streaming simple.
- `scripts/run_long_validation.py` : validation longue du comportement adaptatif.
- `scripts/optuna_tuning.py` : tuning offline limité des hyperparamètres.
- `monitoring/` : Prometheus et Grafana.
- `tests/` : tests unitaires et comportementaux.

## Lancement local

Créer un environnement Python puis installer les dépendances :

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Lancer l'API :

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Endpoints principaux :
- `GET /` : informations API ;
- `GET /health` : état du service ;
- `POST /predict` : prédiction sur une instance ;
- `GET /metrics_json` : métriques JSON ;
- `GET /metrics` : métriques Prometheus.

Lancer un streaming manuel :

```bash
python -m scripts.run_stream --delay 0.1 --n-instances 1000
```

Si FastAPI répond sur `http://localhost:8000`, cette commande démarre `/stream/start` et alimente Grafana. Ajouter `--local` pour forcer le mode console isolé.

Pour que la console, Streamlit, Prometheus et Grafana affichent exactement le même run, exécuter le flux dans le moteur FastAPI :

```bash
curl -X POST "http://localhost:8000/stream/run?dataset=train&sample_size=1000&reset=true"
python TEST_STREAMING_REAL.py
curl http://localhost:8000/metrics_json
```

`TEST_STREAMING_REAL.py` appelle automatiquement `http://localhost:8000/stream/run` si l'API est disponible. Sinon il repasse en mode local de secours, ce qui ne met pas à jour les dashboards.

Contrôler le streaming continu de l'API :

```bash
curl -X POST http://localhost:8000/stream/start \
  -H "Content-Type: application/json" \
  -d '{"n_instances":1000,"delay":0.1,"dataset":"train","reset":true}'
curl -X POST http://localhost:8000/stream/stop
curl -X POST http://localhost:8000/stream/reset
curl http://localhost:8000/stream/status
```

`/stream/start` exécute le flux dans le même moteur que `/metrics` et `/metrics_json`. C'est ce mode qu'il faut utiliser pour Grafana : Prometheus scrape l'API pendant que les instances avancent une par une.

Métriques Prometheus principales :
- `auto_ml_instances_total`
- `auto_ml_current_instance`
- `auto_ml_global_accuracy`
- `auto_ml_rolling_accuracy`
- `auto_ml_model_switches_total`
- `auto_ml_drift_count_total`
- `auto_ml_active_model_code`
- `auto_ml_candidate_model_code`
- `auto_ml_last_switch_instance`
- `auto_ml_switch_event`
- `auto_ml_latency_ms`
- `auto_ml_cpu_usage`
- `auto_ml_ram_usage`

Mapping modèles pour Grafana :
- `hoeffding_tree = 1`
- `logreg_online = 2`
- `naive_bayes = 3`
- `knn = 4`
- `knn_adwin = 5`
- `sgd_classifier = 6`

Dans le scénario `TEST_STREAMING_REAL.py` sur 1000 instances train, le switch attendu est explicite : instance `301`, de `hoeffding_tree` vers `sgd_classifier`, avec une raison de type `stable_bandit_switch`.

## Docker

```bash
docker compose up --build -d
```

Services attendus :
- API FastAPI : http://localhost:8000
- Prometheus : http://localhost:9090
- Grafana : http://localhost:3000
- Streamlit : http://localhost:8501

Les données `data/raw/*.csv` sont nécessaires au streaming dans le conteneur.

## Grafana automatique

Grafana ne nécessite aucune configuration manuelle dans l'interface. Docker Compose provisionne automatiquement :

- la datasource Prometheus depuis `monitoring/grafana_provisioning/datasources/prometheus.yml` ;
- le dashboard depuis `monitoring/grafana_dashboard.json` ;
- le provider de dashboards depuis `monitoring/grafana_provisioning/dashboards/dashboard.yml` ;
- Prometheus avec un `scrape_interval` de `1s` depuis `monitoring/prometheus.yml`.

Lancer toute la stack :

```bash
docker compose up --build -d
```

Ouvrir ensuite Grafana :

```text
http://localhost:3000
```

Identifiants :

```text
admin / admin
```

Le dashboard `Auto-ML Adaptatif - Grafana Automatique` est importé automatiquement. Il contient les panels suivants :

- `Current Instance`
- `Global Accuracy`
- `Rolling Accuracy`
- `Model Switches`
- `Drift Count`
- `Instances Over Time`
- `Accuracy Timeline`
- `Active Model Timeline`
- `Switch and Drift Timeline`
- `CPU / RAM`

Pour lancer une démonstration temps réel visible dans Grafana :

```bash
curl -X POST http://localhost:8000/stream/start \
  -H "Content-Type: application/json" \
  -d '{"n_instances":1000,"delay":0.1,"dataset":"train"}'
```

Chaque nouveau run lancé par `/stream/start` ou `/stream/run` réinitialise automatiquement le moteur et les métriques Prometheus avant de traiter les instances. Il n'est donc pas nécessaire de créer le dashboard, d'ajouter la datasource, ni de cliquer sur `Import` dans Grafana.

Vérifications rapides :

```bash
curl http://localhost:8000/stream/status
curl "http://localhost:9090/api/v1/query?query=auto_ml_current_instance"
curl "http://localhost:9090/api/v1/query?query=auto_ml_active_model_code"
curl "http://localhost:9090/api/v1/query?query=auto_ml_model_switches_total"
```

Pendant le run de 1000 instances, Grafana doit montrer :

- `Instances Over Time` qui monte progressivement de `0` à `1000` ;
- une annotation et/ou un compteur de switch autour de l'instance `301` ;
- `Active Model Timeline` qui passe de `1` (`hoeffding_tree`) à `6` (`sgd_classifier`).

## Démo temps réel Grafana

1. Démarrer les services :

```bash
docker compose up --build -d
```

2. Ouvrir Grafana : http://localhost:3000 avec `admin/admin`. La datasource et le dashboard sont déjà provisionnés automatiquement.

3. Démarrer le streaming ralenti. Le reset des métriques est automatique avant le run :

```bash
curl -X POST http://localhost:8000/stream/start \
  -H "Content-Type: application/json" \
  -d '{"n_instances":1000,"delay":0.1,"dataset":"train"}'
```

4. Observer le dashboard `Auto-ML Adaptatif - Grafana Automatique` :
- `Instances Over Time` monte progressivement de 0 à 1000 ;
- `Accuracy Timeline` trace `auto_ml_global_accuracy` et `auto_ml_rolling_accuracy` pendant le run ;
- `Active Model Timeline` vaut `1` au départ, puis `6` après le switch attendu autour de l'instance `301` ;
- `Switch and Drift Timeline` affiche les compteurs de switches et de drifts ;
- `CPU / RAM` se met à jour pendant l'exécution.

La commande équivalente côté script est :

```bash
python TEST_STREAMING_REAL.py --delay 0.1 --n-instances 1000
```

Si l'API FastAPI est disponible, ce script démarre le run dans FastAPI pour que Prometheus et Grafana lisent le même moteur. Avec `--delay 0.1`, il affiche aussi une progression console (`instances`, `active_model`, `rolling_accuracy`, `drift_count`, `model_switches`) pendant que Grafana observe le même run. Si l'API est indisponible, il passe en mode local de secours, utile pour debug mais invisible dans Grafana.

## Tests et validations

Tests unitaires :

```bash
python -m pytest -q
```

Validation streaming réel :

```bash
python TEST_STREAMING_REAL.py
```

Scénario expérimental de drift artificiel :

```bash
python -m scripts.test_artificial_drift
```

Ce scénario ne remplace pas les résultats principaux du rapport. Il sert uniquement à valider fonctionnellement que la chaîne ADWIN + Page-Hinkley peut signaler une rupture lorsque le flux est volontairement construit en deux phases très différentes. Les labels UNSW-NB15 sont conservés; la phase 2 réordonne fortement la distribution par classe et perturbe des features numériques de manière contrôlée. En cas de détection, le moteur applique un `light_soft_reset` : reset du bandit pour relancer l'exploration, cooldown remis à zéro, détecteurs ADWIN/Page-Hinkley réinitialisés. Les modèles online ne sont pas reconstruits et il n'y a pas de réentraînement complet.

Avec Docker, la commande de vérification recommandée est :

```bash
docker compose up --build -d
python TEST_STREAMING_REAL.py
curl http://localhost:8000/metrics_json
curl "http://localhost:9090/api/v1/query?query=auto_ml_global_accuracy"
```

Les valeurs attendues dans ces trois sorties doivent décrire le même moteur FastAPI : `global_accuracy`, `rolling_accuracy`, `active_model`, `candidate_model`, `model_switches` et `drift_count`. Grafana lit Prometheus, qui scrape `api:8000/metrics`; Streamlit lit `api:8000/metrics_json` dans Docker.

Validation longue :

```bash
python -m scripts.run_long_validation
```

Pour une vérification plus rapide :

```bash
python -m scripts.run_long_validation --n 2000 --print-every 500
```

Tuning Optuna offline :

```bash
python -m scripts.optuna_tuning
```

## Bandit et filtre de stabilité

Chaque instance est évaluée par tous les modèles candidats. Ces prédictions shadow mettent à jour :
- les scores rolling par modèle ;
- les compteurs/corrects par modèle ;
- les récompenses du bandit pour tous les bras, pas seulement le modèle actif.

Le bandit propose ensuite un candidat. Le moteur ne switch pas immédiatement : le modèle actif change seulement si les conditions suivantes sont réunies :
- nombre minimal d'instances globales atteint ;
- cooldown terminé ;
- modèle courant et candidat assez évalués ;
- score rolling du candidat supérieur au score rolling du modèle actif ;
- gain supérieur à `SWITCH_MARGIN` et `CONFIDENCE_THRESHOLD`.

Cette séparation évite le blocage UCB1 où un bras jamais activé gardait `count=0` et était reproposé indéfiniment sans recevoir d'évaluation.

## k-NN et KNN_ADWIN

Le projet expose deux variantes :
- `knn` : baseline avec `river.neighbors.KNNClassifier` seul. Ce n'est pas un vrai KNN_ADWIN.
- `knn_adwin` : wrapper simple et défendable qui utilise `KNNClassifier` pour prédire, surveille l'erreur du modèle avec un ADWIN local, puis réinitialise légèrement l'historique k-NN quand ce détecteur signale une dérive.

Cette variante `knn_adwin` n'est pas une implémentation native officielle `KNN_ADWIN` fournie par River. Elle répond au besoin pédagogique d'un k-NN couplé à ADWIN sans inventer un réentraînement complet.

## Drift

Le moteur applique ADWIN et Page-Hinkley sur l'erreur instantanée du modèle actif. Une dérive est comptée seulement quand les deux détecteurs signalent un changement, afin de limiter les faux positifs.

Le reset en cas de dérive est volontairement léger :
- atténuation ou reset de l'état du bandit ;
- reset des détecteurs ;
- remise à zéro du cooldown.

Il n'y a pas de réentraînement complet ni de reconstruction automatique des modèles. Les modèles continuent simplement leur apprentissage incrémental sur le flux.

## Limites connues

- Ce n'est pas un AutoML complet : pas de recherche automatique d'architectures ni de feature engineering avancé.
- Le k-NN online peut rendre les validations longues coûteuses.
- Les premiers segments du dataset peuvent être déséquilibrés, ce qui peut produire une accuracy initiale élevée.
- Optuna est offline et limité à quelques hyperparamètres.
- Le reset drift reste léger ; il ne remplace pas une stratégie de réentraînement complète.
