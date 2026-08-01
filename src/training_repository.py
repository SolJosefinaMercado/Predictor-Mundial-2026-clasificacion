# =====================================
# IMPORTS
# =====================================

import pandas as pd

from src.config import TRAINING_DATASET_FILE

# =====================================
# CLASE
# =====================================

class TrainingRepository:
    """
    Contiene el dataset histórico utilizado
    durante el entrenamiento.

    Este repositorio será utilizado para
    consultar partidos históricos durante
    la simulación.
    """

    def __init__(self):
        self.dataset = None
        self.cargar_dataset()

    # ---------------------------------

    def cargar_dataset(self):

        if not TRAINING_DATASET_FILE.exists():
            raise FileNotFoundError(
                f"No se encontró {TRAINING_DATASET_FILE}"
            )

        self.dataset = pd.read_csv(TRAINING_DATASET_FILE)

        print("=" * 60)
        print("TRAINING REPOSITORY")
        print("=" * 60)
        print(f"Partidos cargados: {len(self.dataset)}")
        print()

    # ---------------------------------

    def obtener_dataset(self):
        return self.dataset