# Configuration du Dashboard Grafana pour Auto-ML Adaptatif

## Méthode Recommandée : Utilisation de Docker Compose

Le projet inclut maintenant une configuration Docker Compose complète pour lancer automatiquement Prometheus et Grafana avec le dashboard pré-configuré.

### Étapes

1. **Lancer tous les services** :
   ```bash
   docker-compose up -d
   ```

2. **Vérifier que tout fonctionne** :
   - API : http://localhost:8000
   - Streamlit Dashboard : http://localhost:8501
   - Prometheus : http://localhost:9090
   - Grafana : http://localhost:3000 (login: admin/admin)

3. **Lancer le streaming** :
   ```bash
   curl -X POST http://localhost:8000/stream/reset
   curl -X POST http://localhost:8000/stream/start \
     -H "Content-Type: application/json" \
     -d '{"n_instances":1000,"delay":0.1,"dataset":"train","reset":true}'
   ```

   Alternative équivalente si l'API est disponible :
   ```bash
   python -m scripts.run_stream --delay 0.1 --n-instances 1000
   ```

4. **Accéder au dashboard Grafana** :
   - Ouvrir http://localhost:3000
   - Login : admin / admin
   - Le dashboard "Auto-ML Adaptatif - Streaming Temps Reel" devrait être automatiquement disponible

### Ce qui est Automatisé
- ✅ Prometheus configuré avec `monitoring/prometheus.yml`
- ✅ Data source Prometheus ajoutée automatiquement dans Grafana
- ✅ Dashboard importé automatiquement depuis `monitoring/grafana_dashboard.json`

## Méthode Alternative : Installation Locale

Si vous préférez installer localement :

### 1. Installer Prometheus
```bash
# macOS avec Homebrew
brew install prometheus

# Lancer avec la config
prometheus --config.file=monitoring/prometheus.yml
```

### 2. Installer Grafana
```bash
# macOS avec Homebrew
brew install grafana

# Lancer
brew services start grafana
```

### 3. Configurer Grafana
1. Ouvrir http://localhost:3000
2. Login par défaut : admin/admin
3. Ajouter data source Prometheus : http://localhost:9090
4. Importer le dashboard : Upload `monitoring/grafana_dashboard.json`

## Métriques Disponibles
- `auto_ml_global_accuracy` : Précision globale
- `auto_ml_rolling_accuracy` : Précision glissante
- `auto_ml_instances_total` : Instances du run courant
- `auto_ml_current_instance` : Instance courante du run streaming
- `auto_ml_model_switches_total` : Nombre total de changements de modèle
- `auto_ml_drift_count_total` : Nombre total de dérives détectées
- `auto_ml_active_model_code` : Code numérique du modèle actif
- `auto_ml_candidate_model_code` : Code numérique du dernier candidat
- `auto_ml_last_switch_instance` : Instance du dernier switch
- `auto_ml_switch_event` : Événement de switch avec labels instance/old/new/reason
- `auto_ml_latency_ms` : Latence moyenne en ms
- `auto_ml_cpu_usage` : Utilisation CPU (%)
- `auto_ml_ram_usage` : Utilisation RAM (%)
- `auto_ml_model_accuracy{model}` : Précision par modèle
- `auto_ml_bandit_value{model}` : Valeur estimée du bandit par modèle

Mapping modèles : `hoeffding_tree=1`, `logreg_online=2`, `naive_bayes=3`, `knn=4`, `knn_adwin=5`, `sgd_classifier=6`.

## Dépannage
- Si les métriques n'apparaissent pas, vérifier que l'API tourne et que Prometheus scrape correctement
- Dans Grafana, aller dans Explore pour tester les requêtes PromQL
- Le dashboard se rafraîchit automatiquement toutes les 5 secondes
