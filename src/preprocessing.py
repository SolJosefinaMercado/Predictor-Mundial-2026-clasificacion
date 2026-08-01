# =====================================
# IMPORTS
# =====================================
import pandas as pd
from src.config import TRAINING_DATASET_FILE, FEATURE_COLUMNS


class DataPreprocessor:
    """
    Carga el dataset de entrenamiento y separa las variables (X)
    del target (y), usando FEATURE_COLUMNS como única fuente de
    verdad sobre qué columnas son features. Usado por train_pipeline.
    """

    def __init__(self):
        self.dataset = None

    def cargar_dataset(self):
        """Carga dataset_training.csv desde disco."""
        self.dataset = pd.read_csv(TRAINING_DATASET_FILE)

    def separar_xy(self):
        """Devuelve (X, y) listos para train_test_split."""
        # Antes se armaba X haciendo drop() de las columnas que no
        # servían como feature. Ahora se seleccionan directamente las
        # columnas de FEATURE_COLUMNS (definidas una sola vez en
        # config.py), para que sea imposible que este dataset y el
        # que usa GoalsEstimator queden con features distintas.
        X = self.dataset[FEATURE_COLUMNS]

        y = self.dataset["target"]

        return X, y
