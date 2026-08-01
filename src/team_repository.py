import pandas as pd
from src.config import DATASET_BASE_FILE


# =====================================
# CONSTANTES
# =====================================

TEAM_COLUMNS = [
    "country",
    "rank",
    "country_code",
    "rank_max",
    "elo_points_max",
    "rank_avg",
    "elo_points_avg",
    "rank_min",
    "elo_points_min",
]

# =====================================
# CLASE
# =====================================

class TeamRepository:
    """
    Contiene la información estática de las selecciones.

    Se utiliza únicamente durante la simulación
    para construir el vector de entrada que
    recibe el modelo entrenado.
    """

    def __init__(self):
        self.teams = None
        self.cargar_dataset()
        # inicia y ejecuta cargar_dataset()
        # que va a cargar el dataset procesado en self.teams

    def cargar_dataset(self):
        if not DATASET_BASE_FILE.exists():
            return

        df = pd.read_csv(DATASET_BASE_FILE, sep=';')

        # filtrado de columnas útiles
        df = df[TEAM_COLUMNS]

        df.dropna(inplace=True)
        df.set_index("country", inplace=True)
        self.teams = df

        print("=" * 60)
        print("TEAM REPOSITORY")
        print()
        print(f"Selecciones cargadas: {len(self.teams)}")
        print("=" * 60)

    def obtener_seleccion(self, country):
        if self.teams is None:
            return None
        if country not in self.teams.index:
            return None
        return self.teams.loc[country]  # devuelve la serie de country
