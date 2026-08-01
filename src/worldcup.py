import pandas as pd
from src.config import WORLDCUP_MATCHES_FILE
from src.logger import SimulationLogger


class WorldCupRepository:
    """Carga y expone el calendario de partidos del Mundial (CSV de entrada)."""

    def __init__(self):
        self.matches = pd.read_csv(WORLDCUP_MATCHES_FILE)

    def obtener_partidos(self):
        return self.matches


class WorldCupSimulator:
    """
    Recorre todo el calendario del Mundial, simulando cada partido
    (con resultados reales o con un modelo puntual) y exportando un
    CSV con el detalle de cada predicción y la evolución del Elo.
    """

    def __init__(self, simulator, repository):

        self.simulator = simulator
        self.repository = repository
        self.logger = SimulationLogger(
            "outputs/predictions/worldcup_predictions.csv"
        )

    def simular_mundial(self, modelo_simulacion=None):
        """
        Simula todos los partidos del CSV de entrada. Si
        modelo_simulacion es None, usa los resultados reales para
        actualizar el Elo con los 4 modelos en paralelo (modo FIFA).
        Si se pasa un modelo puntual, ese modelo estima sus propios
        goles para avanzar el torneo sin resultados reales.
        """

        # Si el menú ya se usó antes en esta misma sesión, hay que
        # vaciar las filas de la corrida anterior. Si no, el CSV de
        # esta simulación terminaría incluyendo también los
        # partidos de una simulación previa con otro modelo.
        self.logger.reset()

        partidos = self.repository.obtener_partidos()

        for i, partido in partidos.iterrows():

            print("=" * 60)
            print(f"PARTIDO {i + 1}/{len(partidos)}")
            print(f"{partido['home_team']} vs {partido['away_team']}")
            print("=" * 60)

            # ======================================
            # Simulación
            # ======================================

            if modelo_simulacion is None:

                resultado = self.simulator.simular_y_actualizar(
                    home_team=partido["home_team"],
                    away_team=partido["away_team"],
                    real_home=partido["home_score"],
                    real_away=partido["away_score"]
                )

            else:

                resultado = self.simulator.simular_y_actualizar(
                    home_team=partido["home_team"],
                    away_team=partido["away_team"],
                    modelo_simulacion=modelo_simulacion
                )

            # ======================================
            # Información base
            # ======================================

            fila = {
                'partido': i + 1,

                "date": partido["date"],
                "stage": partido["stage"],

                'modelo_simulacion': (modelo_simulacion if modelo_simulacion else 'real'),

                "home_team": resultado["home_team"],
                "away_team": resultado["away_team"],

                "real_home": resultado["real_home"],
                "real_away": resultado["real_away"],

                "elo_home_before": resultado["elo_home_before"],
                "elo_home_after": resultado["elo_home_after"],

                "elo_away_before": resultado["elo_away_before"],
                "elo_away_after": resultado["elo_away_after"]

            }

            # ======================================
            # Resultados de cada modelo
            # ======================================

            for nombre_modelo, datos in resultado["modelos"].items():
                if modelo_simulacion is not None:
                    if nombre_modelo != modelo_simulacion:
                        continue

                fila[f"{nombre_modelo}_winner"] = datos["resultado"]

                fila[f"{nombre_modelo}_prob_home"] = datos["probabilidades"][resultado["home_team"]]
                fila[f"{nombre_modelo}_prob_draw"] = datos["probabilidades"]["Empate"]
                fila[f"{nombre_modelo}_prob_away"] = datos["probabilidades"][resultado["away_team"]]

                if datos["goles_esperados"] is not None:

                    fila[f"{nombre_modelo}_goals_home"] = datos["goles_esperados"]["local"]
                    fila[f"{nombre_modelo}_goals_away"] = datos["goles_esperados"]["visitante"]

                else:

                    fila[f"{nombre_modelo}_goals_home"] = None
                    fila[f"{nombre_modelo}_goals_away"] = None

            # ======================================
            # Guardar fila
            # ======================================

            self.logger.registrar(fila)

        # ======================================
        # Exportar CSV
        # ======================================

        self.logger.guardar()

        print()
        print("✓ Mundial simulado correctamente.")
