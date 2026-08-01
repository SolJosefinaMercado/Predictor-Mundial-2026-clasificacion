from joblib import load

from src.config import (
    MODEL_KNN_FILE,
    MODEL_DECISION_TREE_FILE,
    MODEL_RANDOM_FOREST_FILE,
    MODEL_XGBOOST_FILE,
)


class ModelLoader:
    """
    Carga y mantiene en memoria los 4 modelos entrenados (.pkl),
    para que el resto del proyecto pueda pedirlos por nombre sin
    saber dónde están guardados en disco.
    """

    def __init__(self):
        self.models = {}

    def cargar_modelo(self, nombre, ruta):
        """Carga un modelo individual desde disco y lo guarda en memoria."""

        modelo = load(ruta)
        # self.models es el diccionario con
        # clave nombre del mdoelo, valor archivo del modelo entrenado
        self.models[nombre] = modelo

        return modelo

    def cargar_todos(self):
        """Carga los 4 modelos entrenados en la etapa previa."""

        self.cargar_modelo("knn", MODEL_KNN_FILE)
        self.cargar_modelo("decision_tree", MODEL_DECISION_TREE_FILE)
        self.cargar_modelo("random_forest", MODEL_RANDOM_FOREST_FILE)
        self.cargar_modelo("xgboost", MODEL_XGBOOST_FILE)

        print("=" * 60)
        print("MODEL LOADER")
        print("=" * 60)

        for nombre in self.models:
            print(f"✓ Modelo cargado: {nombre}")

        print()

    def obtener_modelos(self):
        """Devuelve todos los modelos cargados."""
        return self.models

    def obtener_todos(self):
        """Alias de obtener_modelos()."""
        return self.models

    def obtener_modelo(self, nombre):
        """Devuelve un modelo individual por nombre, desde el diccionario."""
        return self.models.get(nombre)
