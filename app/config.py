import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"

TARGET_COL = "label"

DROP_COLS = ["id", "attack_cat"]

# Bandit et hyperparamètres
EPSILON = 0.05
ROLLING_WINDOW_SIZE = 10000  # Fenêtre glissante
DRIFT_RESET_ENABLED = True
SWITCH_MARGIN = 0.02
CONFIDENCE_THRESHOLD = 0.01
# Regret / switch policy
ACTIVE_DEGRADATION_THRESHOLD = 0.025
MIN_SAMPLES_BEFORE_SWITCH = 300
MIN_MODEL_EVALS_BEFORE_SWITCH = 50
SWITCH_COOLDOWN = 120
LATENCY_PENALTY_WEIGHT = 0.01

# Dérive: ADWIN
ADWIN_DELTA = 0.0008

# Dérive: Page-Hinkley
PH_THRESHOLD = 5.0
PH_DELTA = 0.002  # Différence minimale pour détecter dérive
PH_LAMBDA = 0.5
PH_RESET_ENABLED = True

# Saisonnalité
SEASONALITY_WINDOW = 5000  # Détecter patterns toutes les 5000 instances
SEASONALITY_ENABLED = True

# Simulation de saisonnalité: ratio de variance intra-fenêtre vs globale
SEASONALITY_VARIANCE_RATIO = 2.5

# Streaming
STREAM_DELAY = float(os.getenv("STREAM_DELAY", "0.0"))
STREAM_SLEEP_SECONDS = STREAM_DELAY

# Bandit: Selector (epsilon-greedy ou ucb1)
BANDIT_TYPE = "ucb1"  # ou "epsilon-greedy"
UCB1_C = 0.5  # Paramètre d'exploitation/exploration pour UCB1
