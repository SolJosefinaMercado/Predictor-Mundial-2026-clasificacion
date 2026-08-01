# =====================================
# IMPORTS
# =====================================

import pandas as pd

from src.config import FEATURE_COLUMNS
from src.goals_estimator import GoalsEstimator

# =====================================
# CLASE
# =====================================

class Predictor:
    """
    Arma el vector de features de un partido y ejecuta uno o los 4
    modelos de clasificación para predecir el resultado, junto con
    los goles esperados (vía GoalsEstimator, igual para los 4).
    """

    def __init__(
        self,
        elo_system,
        team_repository,
        training_repository,
        model_loader
    ):

        self.elo_system = elo_system
        self.team_repository = team_repository
        self.training_repository = training_repository
        self.model_loader = model_loader

        # Antes acá se leía DECISION_TREE_LEAVES_FILE, que solo
        # servía para estimar goles con Decision Tree. Ahora
        # training_repository (que antes no se usaba para nada)
        # alimenta un estimador de goles que sirve para cualquier
        # modelo.
        self.goals_estimator = GoalsEstimator(
            training_repository,
            FEATURE_COLUMNS
        )

    # --------------------------------------------------
    # PREDICTOR DE GOLES
    # --------------------------------------------------
    # Ya no depende de qué modelo se está usando: la misma
    # estimación de goles esperados se calcula una sola vez por
    # partido y se reutiliza para los 4 modelos.

    def predecir_goles(self, partido):
        return self.goals_estimator.estimar_goles(partido)

    # --------------------------------------------------
    # Construcción del partido
    # --------------------------------------------------

    def preparar_partido(self, home_team, away_team):

        home = self.team_repository.obtener_seleccion(home_team)
        away = self.team_repository.obtener_seleccion(away_team)

        if home is None:
            raise ValueError(
                f"No se encontró información para {home_team}"
            )

        if away is None:
            raise ValueError(
                f"No se encontró información para {away_team}"
            )

        partido = {

            "home_elo":
                self.elo_system.obtener_rating(home_team),

            "home_rank_avg":
                home["rank_avg"],

            "home_rating_avg":
                home["elo_points_avg"],

            "away_elo":
                self.elo_system.obtener_rating(away_team),

            "away_rank_avg":
                away["rank_avg"],

            "away_rating_avg":
                away["elo_points_avg"]

        }

        return pd.DataFrame([partido])

    # --------------------------------------------------
    # Ejecutar un modelo
    # --------------------------------------------------

    def ejecutar_modelo(
        self,
        home_team,
        away_team,
        nombre_modelo,
        partido,
        goles_esperados
    ):

        modelo = self.model_loader.obtener_modelo(
            nombre_modelo
        )

        if modelo is None:
            raise ValueError(
                f"Modelo {nombre_modelo} no encontrado"
            )

        prediccion = modelo.predict(partido)[0]

        probabilidades = modelo.predict_proba(partido)[0]

        probabilidades_dict = {

            home_team:
                round(probabilidades[2] * 100, 2),

            "Empate":
                round(probabilidades[1] * 100, 2),

            away_team:
                round(probabilidades[0] * 100, 2)

        }

        return {

            "modelo": nombre_modelo,

            "prediccion": prediccion,

            "resultado": self.interpretar_resultado(
                prediccion,
                home_team,
                away_team
            ),

            "probabilidades": probabilidades_dict,

            "goles_esperados": goles_esperados

        }

    # --------------------------------------------------
    # Ejecutar modelos
    # --------------------------------------------------

    def predecir_partido(
        self,
        home_team,
        away_team,
        modelo=None
    ):

        resultados = {}

        # El partido y los goles esperados se calculan UNA SOLA VEZ
        # acá, en vez de recalcularlos adentro de cada modelo (antes
        # además solo existían para Decision Tree).
        partido = self.preparar_partido(home_team, away_team)
        goles_esperados = self.predecir_goles(partido)

        # Predicción individual → todos los modelos
        if modelo is None:

            modelos = self.model_loader.obtener_todos()

        # Simulación Mundial → un solo modelo
        else:

            modelos = {
                modelo:
                    self.model_loader.obtener_modelo(modelo)
            }

        for nombre_modelo in modelos.keys():

            resultados[nombre_modelo] = self.ejecutar_modelo(

                home_team,
                away_team,
                nombre_modelo,
                partido,
                goles_esperados

            )

        return resultados

    # --------------------------------------------------
    # Interpretar resultado
    # --------------------------------------------------

    def interpretar_resultado(
        self,
        prediccion,
        home_team,
        away_team
    ):

        if prediccion == 2:
            return f"Ganador: {home_team}"

        elif prediccion == 1:
            return "Empate"

        elif prediccion == 0:
            return f"Ganador: {away_team}"

        return "Resultado desconocido"
