from pathlib import Path

# =====================================
# RUTA PRINCIPAL DEL PROYECTO
# =====================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

# __file__ es una variable especial en Python que contiene la ruta del archivo actual.
# Path(__file__) crea un objeto Path que representa la ruta del archivo actual.
# resolve() convierte la ruta relativa en una ruta absoluta.
# parent.parent nos lleva dos niveles hacia arriba en la jerarquía de directorios,
# lo que nos da la ruta del directorio principal del proyecto.

# =====================================
# DIRECTORIOS
# =====================================

DATA_DIR = PROJECT_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

OUTPUTS_DIR = PROJECT_DIR / "outputs"

FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
RATINGS_DIR = OUTPUTS_DIR / "ratings"

NOTEBOOKS_DIR = PROJECT_DIR / "notebooks"
DOCS_DIR = PROJECT_DIR / "docs"

SRC_DIR = PROJECT_DIR / "src"

# =====================================
# ARCHIVOS
# =====================================

RESULTS_FILE = RAW_DATA_DIR / "results.csv"
ELO_BASE_FILE = RAW_DATA_DIR / "elo_base.csv"
TRAINING_DATASET_FILE = RAW_DATA_DIR / "dataset_training.csv"
DATASET_BASE_FILE = RAW_DATA_DIR / "dataset_base.csv"
WORLDCUP_MATCHES_FILE = RAW_DATA_DIR / 'worldcup_matches.csv'
OUTPUT_RATINGS_FILE = RATINGS_DIR / "elo_simulation.csv"
DECISION_TREE_LEAVES_FILE = OUTPUTS_DIR / "decision_tree_leaves.csv"

MODEL_KNN_FILE = MODELS_DIR / "knn.pkl"
MODEL_DECISION_TREE_FILE = MODELS_DIR / "decision_tree.pkl"
MODEL_RANDOM_FOREST_FILE = MODELS_DIR / "random_forest.pkl"
MODEL_XGBOOST_FILE = MODELS_DIR / "xgboost.pkl"

# =====================================
# FEATURES DEL MODELO
# =====================================
# Columnas que ven los modelos de clasificación y que también usa
# el GoalsEstimator para buscar partidos históricos similares.
# Definidas acá una sola vez para que preprocessing.py y
# goals_estimator.py nunca queden desincronizados entre sí.

FEATURE_COLUMNS = [
    "home_elo",
    "home_rank_avg",
    "home_rating_avg",
    "away_elo",
    "away_rank_avg",
    "away_rating_avg",
]
