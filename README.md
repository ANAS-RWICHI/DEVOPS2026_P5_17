# P5 — Pipeline MLOps complet avec DVC et MLflow

Prévision de la demande d'un distributeur : un pipeline reproductible qui va des
données brutes jusqu'à une API de prévision, avec versionnage des données (DVC),
suivi des expériences et registre de modèles (MLflow), conteneurs (Docker) et
intégration continue (GitHub Actions + CML).

Projet de fin de module DevOps et MLOps — ENSET, 2026-2027.

## Démarrer depuis un clone neuf

Prérequis : Git, Docker avec Docker Compose et une clé Backblaze B2 en lecture
seule, limitée au bucket du projet. Démarrer Docker avant de lancer les commandes.

### 1. Cloner le dépôt et configurer l'accès aux données

```bash
git clone https://github.com/ANAS-RWICHI/DEVOPS2026_P5_17.git
cd DEVOPS2026_P5_17
```

Sous PowerShell :

```powershell
Copy-Item .env.example .env
```

Sous Linux ou macOS :

```bash
cp .env.example .env
```

Dans `.env`, renseigner `AWS_ACCESS_KEY_ID` avec le `keyID` Backblaze et
`AWS_SECRET_ACCESS_KEY` avec l’`applicationKey` de la même clé. Git ignore `.env`.

### 2. Lancer les services

```bash
docker compose config --quiet
docker compose up --build -d
docker compose ps -a
docker compose logs pipeline
```

Au premier lancement, `pipeline` télécharge `data/raw/train.csv` via DVC et
exécute la préparation, l'entraînement, l'évaluation et la promotion dans
MLflow. Le build et l'entraînement peuvent prendre plusieurs minutes. Le
conteneur `pipeline` doit terminer avec `Exited (0)` et le service `api` doit
devenir `healthy`. Si le pipeline échoue, consulter ses logs avant de relancer.

Pour isoler le téléchargement depuis un clone neuf, lancer cette commande
après avoir renseigné `.env` et avant le démarrage complet :

```bash
docker compose run --rm --no-deps --build pipeline dvc pull data/raw/train.csv.dvc
```

### 3. Vérifier l'API et la supervision

| Service | Adresse par défaut |
|---|---|
| MLflow | http://localhost:5000 |
| API et formulaire `/predict` | http://localhost:8000/docs |
| État de l'API et modèle chargé | http://localhost:8000/ready |
| Prometheus et état de la collecte | http://localhost:9090/targets |

Dans Swagger (`/docs`), ouvrir `POST /predict`, cliquer sur **Try it out**
et exécuter la requête d'exemple. La réponse doit inclure `prediction` et
`model_source`. Sous PowerShell, le script suivant vérifie les deux endpoints
et le chargement du modèle MLflow `@production` :

```powershell
.\scripts\smoke_api.ps1
```

Attendre `PASS /ready` et `PASS /predict`. Si `API_PORT` a été modifié,
passer l'URL correspondante avec `-BaseUrl`.

### 4. Arrêter les services

```bash
docker compose down
```

Les volumes nommés conservent le registre MLflow et les métriques Prometheus
entre deux démarrages.

## Architecture

```
params.yaml ──┐
              ▼
 train.csv → prepare → featurize → train → evaluate → promote       (dvc.yaml)
 (Kaggle,      │          │         │         │          │
  via DVC) data/processed data/features       │          └─ alias « production »
                                    │         │             dans le registre MLflow
                                    └── run MLflow : paramètres, métriques,
                                        modèle, commit Git, empreinte des données
                                                                     │
                                              API FastAPI ◄──────────┘
                                   /predict  /health  /ready  /metrics  /reload
```

| Étape DVC | Rôle | Sortie |
|---|---|---|
| — | Données brutes Kaggle, suivies par `data/raw/train.csv.dvc` | `data/raw/train.csv` |
| `prepare` | Dédoublonnage, imputation des ventes manquantes ou négatives | `data/processed/sales_clean.csv` |
| `featurize` | Retards, moyennes glissantes, calendrier ; découpage chronologique | `data/features/{train,test}.csv` |
| `train` | Entraînement, journalisation MLflow, enregistrement d'une version dans le registre | `models/model.pkl`, `models/run.json` |
| `evaluate` | RMSE, MAE, WAPE sur la période de test, comparaison au modèle naïf | `metrics/metrics.json`, figure |
| `promote` | Applique la règle de promotion | `metrics/promotion.json` |

**Règle de promotion** (`params.yaml > promote`) : une version reçoit l'alias
`production` seulement si son RMSE de test est sous le seuil `max_rmse` **et**
meilleur que celui du modèle actuellement en production. Retour arrière :
déplacer l'alias vers une version précédente dans MLflow, puis `POST /reload`.

**Modèles disponibles** (`params.yaml > train.model`) : `naive` (ventes de la
semaine précédente, sert de référence), `ridge`, `random_forest`, `gbr`.

## Structure du dépôt

```
src/data/prepare.py                nettoyage des données brutes
src/data/sample.py                 jeu synthétique de substitution (tests, essais sans le fichier Kaggle)
src/features.py                    variables (partagées par le pipeline et l'API)
src/models.py, train.py, evaluate.py, promote.py
src/api/main.py                    API FastAPI
tests/unit/                        tests du code de préparation, des variables, de l'API
tests/model/                       tests de validation du modèle entraîné
dvc.yaml, params.yaml              pipeline et paramètres
requirements.txt, constraints.txt  dépendances directes et versions figées de tout l'arbre
Dockerfile, docker-compose.yml     image multi-étapes et services
.github/workflows/ci.yml           intégration continue
```

## Travailler en local (sans Docker)

Python 3.12.

```bash
python -m venv .venv
```

```bash
.venv/Scripts/pip install -r requirements-dev.txt -c constraints.txt
```

(sous Linux/macOS : `.venv/bin/pip`, et activer l'environnement avant la suite.)

```bash
dvc repro
```

```bash
pytest
```

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Sans serveur, MLflow écrit dans `mlflow.db` et `mlruns/` (ignorés par Git).
Lancer une expérience : modifier `params.yaml`, puis `dvc repro` ; seules les
étapes concernées sont rejouées. `dvc metrics diff` compare avec le dernier commit.

## Variables d'environnement

Les deux variables Backblaze sont nécessaires lorsque le pipeline doit récupérer
le fichier `train.csv` depuis le remote DVC. Docker Compose les transmet au
service `pipeline`.

| Variable | Défaut | Rôle |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` (dans Compose : `http://mlflow:5000`) | Serveur de suivi et registre |
| `MODEL_NAME` | `demand-forecast` | Nom du modèle dans le registre |
| `MLFLOW_PORT` | `5000` | Port publié du serveur MLflow |
| `API_PORT` | `8000` | Port publié de l'API |
| `PROMETHEUS_PORT` | `9090` | Port local de Prometheus |
| `AWS_ACCESS_KEY_ID` | — | `keyID` de la clé Backblaze B2 en lecture seule |
| `AWS_SECRET_ACCESS_KEY` | — | `applicationKey` de cette même clé Backblaze B2 |

## Intégration continue

À chaque push sur `main` et à chaque pull request (`.github/workflows/ci.yml`) :

1. `ruff` et tests unitaires ;
2. `dvc repro`, tests de validation du modèle, puis rapport CML (métriques,
   figure, écart avec `main`) publié en commentaire de la pull request ;
3. construction de l'image Docker.

## Données

Jeu réel : **Store Item Demand Forecasting Challenge** (Kaggle),
https://www.kaggle.com/competitions/demand-forecasting-kernels-only — fichier
`train.csv` : ventes quotidiennes de 50 produits dans 10 magasins sur 5 ans
(2013-2017), colonnes `date, store, item, sales`. Aucune donnée personnelle.

Le fichier n'est jamais commité dans Git : il est suivi par DVC
(`data/raw/train.csv.dvc`) et stocké sur le remote DVC. Licence : données de
compétition Kaggle, soumises au règlement de la compétition ; elles ne sont
pas redistribuées publiquement par ce dépôt.

Le remote `origin` est un bucket privé Backblaze B2. Obtenir une clé de
lecture limitée au bucket, puis définir `AWS_ACCESS_KEY_ID` (ID de la clé)
et `AWS_SECRET_ACCESS_KEY` (clé d’application) dans l’environnement local.
Depuis un clone, après installation des dépendances, récupérer le fichier avec :

```bash
dvc pull data/raw/train.csv.dvc
```

Le mainteneur du jeu de données utilise une clé de lecture et d’écriture pour
`dvc push data/raw/train.csv.dvc`. GitHub Actions utilise les secrets
`B2_KEY_ID` et `B2_APPLICATION_KEY` avec une clé distincte de lecture seule.

Pour essayer le pipeline sans le fichier Kaggle, `python -m src.data.sample`
crée un fichier synthétique de même format (à ne pas versionner).

## Supervision de l'API

Avec Docker Compose, ouvrir Prometheus sur http://localhost:9090. La page
`/targets` indique si la collecte de `api:8000/metrics` fonctionne. Envoyer
quelques prédictions pour alimenter les séries, puis tester ces requêtes :

| Indicateur | PromQL |
|---|---|
| Requêtes de prédiction par seconde | `sum(rate(api_requests_total{job="demand-api",path="/predict"}[5m]))` |
| Erreurs HTTP 5xx de prédiction par seconde | `sum(rate(api_requests_total{job="demand-api",path="/predict",status=~"5.."}[5m]))` |
| Latence de prédiction p95 en secondes | `histogram_quantile(0.95, sum by (le) (rate(api_request_duration_seconds_bucket{job="demand-api",path="/predict"}[5m])))` |
| Modèle chargé | `model_loaded{job="demand-api"}` |

L'alerte `DemandApiUnavailable` se déclenche lorsque la collecte échoue
pendant une minute. Pour la démonstration, arrêter `api` avec
`docker compose stop api`, consulter `/alerts`, puis relancer le service avec
`docker compose start api`. Les tests de règles exécutés en CI vérifient le
délai avant déclenchement et le retour à la normale.

## Limites connues

- Sans accès au remote DVC, le pipeline ne peut pas démarrer (les données Kaggle ne sont pas dans Git).
- Le jeu ne contient ni prix ni promotions : le modèle n'utilise que l'historique des ventes et le calendrier.
- Horizon de prévision fixe de 7 jours ; le client de l'API fournit lui-même
  l'historique récent des ventes (pas de base de données côté service).
- Les identifiants magasin et produit sont traités comme des nombres.
- L'API charge le modèle au démarrage : après une promotion, appeler `POST /reload`.
- Les alertes sont visibles dans Prometheus. L'envoi de notifications et le tableau de bord Grafana restent à intégrer.
- Image unique de 1,4 Go (MLflow, DVC et scikit-learn dans la même image).

## Reste à faire

- [x] Télécharger `train.csv` depuis Kaggle et `dvc add`.
- [x] Relancer `dvc repro` sur les vraies données (RMSE 7,72 contre 12,05 pour le modèle naïf) et recaler le seuil `promote.max_rmse` à 10.
- [x] Configurer le remote DVC (Backblaze B2, privé) et `dvc push` (voir « Données »).
- [ ] Comparer plusieurs modèles et documenter les exécutions MLflow.
- [x] Supervision : collecte Prometheus et alerte de disponibilité testée en CI.
- [ ] Tableau de bord Grafana et notifications.
- [ ] Rapport (10 à 15 pages) et diapositives (8 à 12).
