# Lancer le projet en Docker (première fois)

Ce guide explique comment exécuter **Auto-ML Adaptatif** pour la première fois via **Docker Compose** (API FastAPI + Streamlit + Prometheus + Grafana) avec un état cohérent (même instance du moteur) et des métriques qui évoluent.

## Prérequis

- **Docker Desktop** installé et lancé
- **Docker Compose** (inclus avec Docker Desktop)
- Ports libres sur ta machine :
  - **8000** (API)
  - **8501** (Streamlit)
  - **9090** (Prometheus)
  - **3000** (Grafana)

## 1) Démarrage (build + run)

Place-toi à la racine du projet (là où se trouve `docker-compose.yml`), puis lance :

```bash
docker compose up -d --build
```

Attends ~30–90 secondes (téléchargement d’images + build).

## 2) Accès aux services

- **API FastAPI** : `http://localhost:8000/`
- **Métriques Prometheus (scrape)** : `http://localhost:8000/metrics`
- **Métriques JSON (pour Streamlit)** : `http://localhost:8000/metrics_json`
- **Streamlit** : `http://localhost:8501`
- **Prometheus UI** : `http://localhost:9090`
- **Grafana** : `http://localhost:3000`
  - Login : `admin`
  - Password : `admin`

## 3) Vérifier que Prometheus scrape bien l’API

1. Ouvre `http://localhost:9090/targets`
2. Vérifie que la target `auto-ml-api` est **UP**

Si elle est DOWN, voir la section **Dépannage**.

## 4) Vérifier que les métriques évoluent

### Dans Prometheus

Ouvre `http://localhost:9090/graph`, puis teste ces requêtes PromQL :

- `auto_ml_global_accuracy`
- `auto_ml_rolling_accuracy`
- `auto_ml_drift_count_total`
- `auto_ml_model_switches_total`
- `auto_ml_avg_latency_ms`
- `auto_ml_cpu_percent`
- `auto_ml_ram_percent`

Tu dois voir des valeurs **non nulles** et qui évoluent avec le temps (surtout `model_switches_total`, `drift_count_total`, `avg_latency_ms`…).

### Dans Grafana

1. Ouvre `http://localhost:3000`
2. Va dans **Dashboards**
3. Ouvre **Auto-ML Adaptatif Dashboard** (provisionné automatiquement)

Si le dashboard n’apparaît pas, tu peux l’importer manuellement :
- Grafana → **Dashboards** → **Import**
- Upload le fichier `monitoring/grafana_dashboard.json`
  - Si Grafana n’affiche rien après upload, utilise l’option **Import via dashboard JSON model** et colle le JSON “dashboard pur” (voir plus bas dans **Dépannage**).

## 5) Arrêter / relancer

### Arrêter

```bash
docker compose down
```

### Arrêter + supprimer les volumes (réinitialiser Prometheus/Grafana)

```bash
docker compose down -v
```

### Relancer

```bash
docker compose up -d
```

## Dépannage (cas fréquents)

### A) “Port is already in use” (8000/8501/9090/3000)

Quelque chose tourne déjà sur le port.

- Option simple : stoppe ce qui tourne puis relance `docker compose up -d`.
- Ou change les ports mappés dans `docker-compose.yml`.

### B) Streamlit affiche “Erreur connexion API …”

En Docker, `localhost` dans Streamlit pointe vers le container Streamlit, pas vers l’API.

Le projet est configuré pour utiliser :

- variable d’environnement `AUTO_ML_API_URL`
- en Docker Compose : `AUTO_ML_API_URL=http://api:8000/metrics_json`

Si tu as modifié la config, vérifie que `AUTO_ML_API_URL` est bien présent dans le service `dashboard` du `docker-compose.yml`, puis recrée le container :

```bash
docker compose up -d --build --force-recreate dashboard
```

### C) Grafana n’importe pas le JSON (page d’import “vide”)

`monitoring/grafana_dashboard.json` est un wrapper `{ "dashboard": { ... } }`.
Si l’UI d’import ne réagit pas, utilise “Import via dashboard JSON model” et colle un JSON au format **dashboard pur** (sans wrapper).

Astuce rapide : dans le fichier, copie uniquement l’objet sous la clé `"dashboard"` (son contenu).

### D) Prometheus UP = 1 mais métriques métier = 0

Assure-toi de ne pas lancer le streaming dans un process séparé.
Dans cette version :
- le streaming démarre automatiquement **dans le process FastAPI** (thread de fond)
- `/metrics` et `/metrics_json` lisent la **même instance** en mémoire

Donc si tout est bien lancé via Compose, les métriques doivent évoluer.

