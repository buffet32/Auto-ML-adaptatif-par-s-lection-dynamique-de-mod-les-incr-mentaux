# Auto-ML adaptatif — Documentation pédagogique (projet complet)

Ce document a pour but de te permettre de **maîtriser** le projet *Auto-ML adaptatif* : comprendre ses objectifs, sa logique algorithmique, son architecture (streaming + online learning + monitoring), et être capable de l’expliquer clairement en soutenance.

> **Idée centrale** : on simule un flux de données (stream), on entraîne des modèles **incrémentaux** (online learning), on choisit dynamiquement le “meilleur” modèle via un **bandit**, on détecte des changements de distribution (**dérive**) via **ADWIN**, et on expose tout en **métriques temps réel** (FastAPI → Prometheus → Grafana, + endpoint JSON pour Streamlit).

---

## 1) Vue d’ensemble du projet

### But du projet
Construire un système de **classification** capable d’apprendre **en continu** à partir d’un flux de données, tout en :
- comparant plusieurs modèles online,
- choisissant automatiquement un modèle actif,
- s’adaptant aux changements (dérives) du flux,
- exposant des métriques observables en temps réel (monitoring).

### Problème traité
En production, les données arrivent souvent **au fil du temps** (réseau, capteurs, logs, transactions). On ne peut pas toujours :
- stocker tout l’historique,
- réentraîner un modèle “batch” régulièrement,
- supposer que la distribution des données reste stable.

Le projet répond à ce contexte : **apprendre instance par instance** et **s’adapter**.

### Pourquoi streaming / online learning ?
- **Streaming** : les observations arrivent séquentiellement (ligne par ligne). On traite une instance, puis la suivante, etc.
- **Online learning** : chaque modèle met à jour ses paramètres **immédiatement** après chaque instance (avec `learn_one` de River), sans réentraîner sur tout le dataset.

### Pourquoi “adaptatif” ?
Le système est dit adaptatif car il modifie son comportement en fonction de ce qu’il observe :
- il **change de modèle actif** via un bandit (exploration/exploitation),
- il **détecte la dérive** (changement de régime) via ADWIN,
- il peut **réinitialiser** les modèles et le bandit en cas de dérive (optionnel via configuration).

---

## 2) Objectifs fonctionnels

### Classification sur flux simulé
Le dataset est lu **ligne par ligne** pour simuler un flux. À chaque ligne :
- prédiction,
- évaluation,
- apprentissage.

### Comparaison de plusieurs modèles incrémentaux
Plusieurs modèles online (ex. Hoeffding Tree, Logistic Regression online, Naive Bayes) prédisent simultanément.

### Sélection dynamique du meilleur modèle
Un **bandit epsilon-greedy** choisit quel modèle sera “actif” (celui qui “compte” pour la performance globale).

### Détection de dérive
Le détecteur **ADWIN** surveille la suite des succès/échecs (0/1) et signale une dérive.

### Monitoring en temps réel
Le système expose des métriques continuellement :
- accuracy globale et glissante,
- dérives, switches,
- latence,
- CPU/RAM,
- modèle courant,
- valeurs du bandit.

### Exposition des métriques via API
FastAPI expose :
- `/metrics` : endpoint Prometheus (format texte)
- `/metrics_json` : endpoint JSON (pour Streamlit)

---

## 3) Architecture globale

### Composants principaux
- **Moteur** : `AdaptiveAutoMLEngine` (cœur algorithmique)
- **Modèles** : pipelines River (prétraitement + classifieurs)
- **Bandit** : `EpsilonGreedyBandit` (sélection adaptative)
- **Dérive** : `river.drift.ADWIN`
- **Métriques** : `MetricsStore` (+ Prometheus client)
- **API** : FastAPI (`app/api.py`)
- **Dashboard** : Streamlit (`dashboard/streamlit_app.py`)
- **Monitoring** : Prometheus + Grafana
- **Containerisation** : Docker + Compose

### Schéma ASCII de l’architecture (flux de données)

```text
                 (simulateur de flux)
      UNSW-NB15 (testing-set.csv) lu ligne par ligne
                         |
                         v
                +-------------------+
                | AdaptiveAutoMLEngine|
                | - modèles (River) |
                | - bandit          |
                | - ADWIN           |
                | - MetricsStore    |
                +-------------------+
                         |
          met à jour métriques en mémoire (accuracy, drift, etc.)
                         |
                         v
                 +------------------+
                 | FastAPI (API)    |
                 |  /metrics        |----> Prometheus scrape (toutes les 5s)
                 |  /metrics_json   |----> Streamlit (toutes les ~2s)
                 +------------------+
                         |
                         v
              +--------------------+         +------------------+
              | Prometheus (TSDB)  | ----->  | Grafana          |
              | - stocke séries    |         | - dashboards     |
              +--------------------+         +------------------+
```

### Flux de données entre composants
1. Le moteur lit une instance \(x, y\) depuis le dataset (stream simulé).
2. Tous les modèles produisent une prédiction.
3. Le bandit choisit un modèle actif.
4. On calcule une **reward** (1 si correct, sinon 0) pour le modèle actif.
5. On met à jour :
   - métriques globales (accuracy, rolling, latency…),
   - bandit (valeurs estimées),
   - détecteur de dérive.
6. Chaque modèle apprend en ligne (`learn_one`).
7. FastAPI expose l’état via `/metrics` et `/metrics_json`.
8. Prometheus scrappe `/metrics`, Grafana affiche.
9. Streamlit appelle `/metrics_json` et affiche.

---

## 4) Dataset utilisé

### UNSW-NB15 (contexte)
UNSW-NB15 est un dataset de cybersécurité (trafic réseau) utilisé pour détecter des attaques / anomalies.

### Rôle des fichiers `training-set` et `testing-set`
- `UNSW_NB15_training-set.csv` : typiquement utilisé pour analyses, exploration, calibration (dans ce projet, le flux principal utilise plutôt le test-set).
- `UNSW_NB15_testing-set.csv` : utilisé ici comme **source du flux simulé** (stream) pour observer une séquence d’instances.

> Dans un vrai streaming, on ne parle pas “train/test” de la même manière : le flux arrive dans le temps. Ici on réutilise le *testing set* pour simuler ce flux.

### Cible `label`
La colonne `label` est la variable à prédire :
- souvent 0 = normal, 1 = attaque (selon le dataset).
Dans le projet, `label` est convertie en `int`.

### Pourquoi retirer `attack_cat` ?
`attack_cat` est une catégorie d’attaque (ex. “DoS”, “Reconnaissance”…). Si on la garde comme feature :
- elle peut “fuiter” de l’information sur la cible,
- elle peut être trop corrélée à `label`,
- elle peut créer un modèle artificiellement performant et peu réaliste.

Le projet la retire via `DROP_COLS = ["id", "attack_cat"]`.

### Colonnes catégorielles et numériques
Le dataset contient des variables :
- **numériques** (débits, durées, compteurs…)
- **catégorielles** (protocoles, services… souvent chaînes de caractères)

Le projet utilise un prétraitement River :
- `StandardScaler` pour numérique,
- `OneHotEncoder` pour catégoriel.

### Pourquoi simuler un data stream ?
Parce que l’objectif est de tester :
- l’apprentissage incrémental,
- l’adaptation (switches + dérive),
- le monitoring temps réel,
sans dépendre d’une vraie source live (Kafka, socket, etc.).

---

## 5) Logique algorithmique détaillée

Cette section correspond au cœur de `AdaptiveAutoMLEngine.process_instance`.

### 5.1 Lecture ligne par ligne
`dataframe_to_stream(df)` génère successivement \((x_i, y_i)\) :
- `x_i` : dictionnaire `{feature: value}`
- `y_i` : entier (label)

### 5.2 Chaque modèle prédit
Pour chaque modèle \(m\) :
- on appelle `predict_one(x)`
- si `None`, on remplace par 0 (fallback)

On obtient un dictionnaire :
- `predictions[model_name] = y_pred`

### 5.3 Le bandit choisit le modèle actif
Le bandit utilisé est **epsilon-greedy** :
- avec probabilité \(\varepsilon\) : **exploration** → choisir un modèle aléatoire
- sinon : **exploitation** → choisir le modèle au meilleur score estimé

Dans le code : `chosen_model = bandit.select_arm()`.

> **Interprétation** : on évite de rester “bloqué” sur un modèle (exploration), tout en favorisant ceux qui performent (exploitation).

### 5.4 Calcul de la reward
On calcule une récompense binaire :
- `reward = 1` si `y_pred == y_true`
- `reward = 0` sinon

Cela transforme la classification en un signal simple “succès/échec” compatible avec :
- le bandit,
- le détecteur de dérive ADWIN.

### 5.5 Mise à jour des métriques (latence, accuracy…)
Le moteur mesure la latence (ms) via `time.perf_counter`, puis met à jour `MetricsStore` :
- `global_seen += 1`
- `global_correct += reward`
- ajout de `reward` dans une fenêtre glissante (deque)
- mise à jour d’une moyenne incrémentale de latence

Le moteur comptabilise aussi :
- les switches de modèle (si le modèle actif change),
- le nombre de dérives détectées.

### 5.6 Mise à jour du bandit
Le bandit met à jour l’estimation du modèle choisi :
- compteur de tirages de ce modèle,
- estimation de reward moyenne (mise à jour incrémentale).

### 5.7 Statistiques par modèle (seen/correct/accuracy)
En plus des métriques globales, le moteur maintient des compteurs par modèle :
- `seen` : nombre d’instances évaluées
- `correct` : nombre de prédictions correctes
- `accuracy` : `correct/seen`

> Point clé : ces stats sont calculées sur **tous** les modèles (ils prédisent tous), pas seulement sur le modèle actif.

### 5.8 Apprentissage online (mise à jour des modèles)
Après la prédiction, chaque modèle apprend :
- `model.learn_one(x, y)`

C’est la logique **préquential** classique en streaming :
1) prédire,
2) observer la vérité,
3) apprendre.

### 5.9 ADWIN : détection de dérive
ADWIN reçoit la suite des rewards (0/1) du modèle actif :
- `drift_detector.update(reward)`

Si `drift_detected == True`, cela signifie que la moyenne du signal a changé de manière statistiquement significative.

### 5.10 Que se passe-t-il lorsqu’une dérive est détectée ?
Quand ADWIN détecte une dérive :
- `drift_count` est incrémenté,
- si `DRIFT_RESET_ENABLED == True` :
  - on **reclone** les modèles à partir des modèles “de base”,
  - on **reset** le bandit (counts/values remis à zéro).

> **Intuition** : si le flux change, des modèles entraînés sur l’ancien régime peuvent devenir moins pertinents. Le reset force une “reconstruction” progressive adaptée au nouveau régime.

---

## 6) Explication détaillée des métriques

Les métriques sont calculées dans `MetricsStore`, puis exposées :
- en JSON via `/metrics_json`,
- en Prometheus via `/metrics` (FastAPI met à jour des Gauges/Counters).

Pour chaque métrique, voici : **définition, calcul, utilité, interprétation, limites**.

### 6.1 Global accuracy (`auto_ml_global_accuracy`)
- **Définition** : proportion totale de prédictions correctes depuis le début.
- **Calcul** : \(\text{global\_accuracy} = \frac{\text{global\_correct}}{\text{global\_seen}}\)
- **Utilité** : mesure globale de performance cumulée.
- **Interprétation** : si elle augmente, le système “apprend” globalement; si elle baisse durablement, possible dérive ou modèle inadapté.
- **Limites** :
  - masque les changements récents (effet d’inertie),
  - peut rester élevée même si le système se dégrade récemment (car l’historique domine).

### 6.2 Rolling accuracy (`auto_ml_rolling_accuracy`)
- **Définition** : accuracy sur une fenêtre glissante des \(N\) dernières instances.
- **Calcul** : moyenne des rewards dans `deque(maxlen=ROLLING_WINDOW_SIZE)`.
- **Utilité** : réagit vite aux changements; très utile en streaming.
- **Interprétation** :
  - chute brutale : suspicion de dérive / changement de régime,
  - remontée : adaptation (modèle/bandit) en cours.
- **Limites** :
  - dépend fortement du choix de la fenêtre \(N\),
  - trop petite → bruit; trop grande → lente.

### 6.3 Average latency (`auto_ml_avg_latency_ms`)
- **Définition** : latence moyenne par instance (ms) du traitement complet.
- **Calcul** : moyenne incrémentale (update online) : `avg += (latency - avg) / count`.
- **Utilité** : vérifier la capacité temps réel (SLA, débit).
- **Interprétation** : hausse → surcharge CPU, modèles plus coûteux, contention…
- **Limites** :
  - la moyenne masque les pics (outliers),
  - ne remplace pas des percentiles (P95/P99).

### 6.4 Model switches (`auto_ml_model_switches_total`)
- **Définition** : nombre total de fois où le modèle actif change.
- **Calcul** : incrément quand `current_model_name != new_model_name`.
- **Utilité** : mesure la “stabilité” de la sélection adaptative.
- **Interprétation** :
  - très élevé → bandit instable, epsilon trop grand, modèles proches,
  - faible → sélection stable (attention à la sous-exploration).
- **Limites** : un nombre élevé n’est pas forcément mauvais si le flux change souvent.

### 6.5 Drift count (`auto_ml_drift_count_total`)
- **Définition** : nombre de dérives détectées par ADWIN.
- **Calcul** : incrément à chaque `drift_detected`.
- **Utilité** : indique des changements statistiques (concept drift).
- **Interprétation** : augmente souvent → flux instable ou signal reward bruité.
- **Limites** :
  - ADWIN observe la reward (0/1), pas la distribution brute des features,
  - si le bandit switch très souvent, le signal est plus bruité.

### 6.6 CPU usage (`auto_ml_cpu_percent`)
- **Définition** : pourcentage CPU mesuré sur la machine.
- **Calcul** : `psutil.cpu_percent(interval=None)`.
- **Utilité** : suivi infra, capacité temps réel.
- **Interprétation** : CPU élevé → risque de latence et saturation.
- **Limites** : mesure globale machine (pas strictement le process).

### 6.7 RAM usage (`auto_ml_ram_percent`)
- **Définition** : pourcentage RAM utilisé (global machine).
- **Calcul** : `psutil.virtual_memory().percent`.
- **Utilité** : détecter surcharge / fuite mémoire.
- **Limites** : mesure globale machine.

### 6.8 Current model (Prometheus : `auto_ml_current_model_info{model_name=...}`)
- **Définition** : indicateur (0/1) du modèle actif courant.
- **Calcul** : labels mis à 0, puis modèle courant mis à 1.
- **Utilité** : comprendre l’évolution des performances en fonction du modèle actif.
- **Limites** : dépend d’une liste de labels connue à l’avance (à maintenir si on ajoute des modèles).

### 6.9 Bandit values (JSON : `bandit_values`)
- **Définition** : estimation de reward moyenne par modèle.
- **Calcul** : \(V_{new} = V_{old} + \frac{(r - V_{old})}{n}\).
- **Utilité** : expliquer pourquoi le bandit préfère certains modèles.
- **Limites** : faible fiabilité au début (peu d’échantillons), dépend de \(\varepsilon\).

---

## 7) Rôle détaillé de chaque fichier

### `app/config.py`
- **Responsabilité** : configuration (paths + hyperparamètres).
- **À comprendre** : `TRAIN_FILE`, `TEST_FILE`, `TARGET_COL`, `DROP_COLS`, `EPSILON`, `ROLLING_WINDOW_SIZE`, `DRIFT_RESET_ENABLED`, `STREAM_SLEEP_SECONDS`.

### `app/data_loader.py`
- **Responsabilité** : lecture CSV + génération du stream.
- **Fonctions clés** : `load_dataframe`, `split_features_target`, `dataframe_to_stream`.
- **À maîtriser** : conversion en dict, suppression de colonnes, typage de `label`.

### `app/models.py`
- **Responsabilité** : pipelines River (prétraitement + modèles).
- **Fonctions clés** : `build_base_models`, `clone_models`.
- **À maîtriser** : gestion features mixtes (SelectType + scaler + one-hot).

### `app/bandit.py`
- **Responsabilité** : bandit epsilon-greedy.
- **Méthodes clés** : `select_arm`, `update`, `reset`.

### `app/metrics_store.py`
- **Responsabilité** : calcul des métriques globales/rolling + latence + ressources.
- **Méthodes clés** : `update_prediction_result`, `register_model_switch`, `register_drift`, `to_dict`.

### `app/streaming_engine.py`
- **Responsabilité** : logique adaptative (modèles + bandit + ADWIN).
- **Classe** : `AdaptiveAutoMLEngine`.
- **À maîtriser** : séquence prédire → reward → drift → learn.

### `app/api.py`
- **Responsabilité** : endpoints + Prometheus + thread de streaming.
- **Endpoints** : `/`, `/metrics`, `/metrics_json`.
- **Point clé** : une instance unique du moteur partagée par tous les consommateurs.

### `dashboard/streamlit_app.py`
- **Responsabilité** : UI temps réel (lecture de `/metrics_json`).
- **Point clé** : URL d’API configurable (Docker vs local) via `AUTO_ML_API_URL`.

### `scripts/run_stream.py`
- **Responsabilité** : exécution standalone pour debug.
- **Note** : inutile pour le monitoring si l’API lance déjà le streaming.

### `monitoring/prometheus.yml`
- **Responsabilité** : configuration scrape Prometheus.
- **À comprendre** : job `auto-ml-api`, target `api:8000` (dans Compose).

### `docker-compose.yml`
- **Responsabilité** : orchestration `api` + `dashboard` + `prometheus` + `grafana`.
- **À comprendre** : réseau Docker, noms de services (`api`, `prometheus`), ports exposés.

### `Dockerfile`
- **Responsabilité** : image Python (requirements + code).
- **CMD** : lance l’API par défaut (Uvicorn).

---

## 8) Cycle d’exécution du projet

1. **Démarrage API** : Uvicorn démarre FastAPI.
2. **Startup FastAPI** : un thread de fond démarre la boucle de streaming.
3. **Streaming** : lecture séquentielle du dataset → `process_instance`.
4. **Online learning** : modèles mis à jour après chaque instance.
5. **Métriques** : `MetricsStore` mis à jour en continu.
6. **Exposition** : `/metrics` (Prometheus) et `/metrics_json` (Streamlit).
7. **Scraping** : Prometheus récupère `/metrics` périodiquement.
8. **Dashboards** : Grafana interroge Prometheus; Streamlit interroge `/metrics_json`.

---

## 9) Interprétation des résultats

### Comment lire le dashboard Grafana
- **Accuracy globale vs rolling** : cumulée vs récente.
- **Drifts** : événements de changement.
- **Switches** : stabilité de sélection.
- **Latence/CPU/RAM** : capacité opérationnelle.
- **Modèle courant** : explique les variations.

### Accuracy élevée
- global + rolling élevées → système stable.
- global élevée mais rolling qui chute → dégradation récente / dérive probable.

### Beaucoup de switches
- \(\varepsilon\) trop élevé (exploration excessive),
- modèles proches,
- flux changeant (meilleur modèle varie).

### Drift
- drift_count qui augmente → changements statistiques détectés.
- drift + chute rolling accuracy → dérive plus “impactante” sur performance.

### Latence et ressources
- latence qui monte → risque de ne pas tenir le temps réel.
- CPU/RAM élevés → besoin d’optimisation ou scaling.

---

## 10) Limites et pistes d’amélioration

### Limites
- **epsilon-greedy** peut être instable (switches élevés).
- **reset drift** peut être trop brutal (perte de connaissance).
- métriques CPU/RAM globales, pas par process.
- pas de persistance d’état du moteur (redémarrage = “oubli”).

### Améliorations
- bandits plus robustes (UCB, Thompson Sampling).
- drift handling plus fin (reset partiel, sauvegarde, ensembles).
- alerting Grafana (seuils accuracy/latence/drift).
- hyperparamètres (epsilon, rolling window, ADWIN).
- ajouter modèles River et métriques de latence/percentiles.

---

## 11) Questions de soutenance probables (avec réponses)

- **Pourquoi online learning ?**  
  Parce que les données arrivent en flux et qu’on doit apprendre sans réentraîner en batch.

- **Pourquoi UNSW-NB15 ?**  
  Dataset réaliste cybersécurité, données mixtes, adapté à une classification binaire et à une simulation de stream.

- **Pourquoi retirer `attack_cat` ?**  
  Risque de fuite d’information (corrélation forte avec `label`), performance artificielle.

- **Pourquoi ADWIN ?**  
  Détection de dérive online, fenêtre adaptative, bonne base académique pour drift.

- **Pourquoi un bandit ?**  
  Pour formaliser exploration/exploitation et sélectionner dynamiquement un modèle sans “oracle”.

- **Pourquoi FastAPI ?**  
  Exposer des endpoints métriques standard, intégrer le stream dans le même process, simplicité d’intégration.

- **Pourquoi Prometheus/Grafana ?**  
  Observabilité time-series standard + dashboards/alerting.

- **Pourquoi Docker ?**  
  Reproductibilité et orchestration simple multi-services.

- **Que signifie rolling accuracy ?**  
  Performance sur les \(N\) dernières instances, sensible aux changements récents.

- **Pourquoi les switches sont élevés ?**  
  Exploration, modèles proches, ou flux non stationnaire.

- **Limites du système ?**  
  Bandit simple, drift reset brut, pas de persistance, métriques ressources globales.

---

## 12) Résumé final

- Flux simulé (UNSW-NB15) → traitement ligne par ligne.
- Modèles River online → `predict_one` puis `learn_one`.
- Bandit epsilon-greedy → sélection adaptative du modèle actif.
- ADWIN sur reward 0/1 → détection de dérive, reset optionnel.
- FastAPI expose `/metrics` (Prometheus) + `/metrics_json` (Streamlit).
- Prometheus scrappe, Grafana visualise, Streamlit affiche en direct.
