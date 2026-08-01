import pandas as pd
from src.config import ELO_BASE_FILE, OUTPUT_RATINGS_FILE


class EloSystem:
    """
    Sistema de rating Elo para las selecciones.

    Carga los ratings desde el CSV de simulación en curso si existe
    (`elo_simulation.csv`), o desde el Elo base pre-Mundial si es la
    primera simulación. Permite actualizar ratings partido a partido
    y volver a los valores base con `reiniciar_ratings()`.
    """

    def __init__(self):
        self.ratings = {}
        self.cargar_ratings()

    def cargar_ratings(self):
        """Carga los ratings desde CSV (vivo o base) a un diccionario."""

        # CSV → DATAFRAME → DICCIONARIO
        # si la simulacion ya inicio carga el csv de Elo vivo
        if OUTPUT_RATINGS_FILE.exists():

            df = pd.read_csv(OUTPUT_RATINGS_FILE)
            df = df[["country", "elo_points_avg"]]

        # Si es la primer simulacion carga Elo 2026 pre mundial
        else:
            if not ELO_BASE_FILE.exists():
                return
            df = pd.read_csv(ELO_BASE_FILE, sep=';')

        # Nombra columnas y limpia nulos de df
        df = df[["country", "elo_points_avg"]]
        df = df[df["country"].notnull() & df["elo_points_avg"].notnull()]

        df = df.set_index("country")

        # .to_dict index : column / contry : elo / self.ratings.get(index) = values
        self.ratings = df["elo_points_avg"].to_dict()
        # esto da el diccionario de puntajes pais:elo
        print("=" * 60)
        print("✅ PUNTAJES ELO CARGADOS")

    def reiniciar_ratings(self):
        """
        Vuelve los ratings a su valor pre-Mundial, descartando
        cualquier actualización guardada de simulaciones anteriores.
        """

        if OUTPUT_RATINGS_FILE.exists():
            OUTPUT_RATINGS_FILE.unlink()

        self.cargar_ratings()

        print("=" * 60)
        print("♻️  ELO REINICIADO A VALORES PRE-MUNDIAL")
        print("=" * 60)

    def obtener_rating(self, country):
        """Devuelve el rating actual de un país, o None si no existe."""
        return self.ratings.get(country, None)

    def actualizar_rating(self, country, new_rating):
        """Actualiza en memoria el rating de un país ya cargado."""
        if country not in self.ratings:
            return
        # actualizacion del value para key = country
        self.ratings[country] = new_rating

    def guardar_ratings(self):
        """Persiste el diccionario de ratings actual en CSV."""

        # DICCIONARIO → DATAFRAME → CSV
        df = pd.DataFrame(
            # Utiliza el dict self.ratings .items() interpreta clave.valor a transf a tupla
            self.ratings.items(),

            # las tuplas son valores en dos columnas, nombra las columnas:
            columns=["country", "elo_points_avg"])

        # OUTPUT_RATINGS_FILE.parent = outputs/ratings
        # .mkdir crea la direccion
        # parents = True (si outputs no existe, lo crea)
        # exist_ok = True (Si ya existe no la pisa)

        OUTPUT_RATINGS_FILE.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(OUTPUT_RATINGS_FILE, index=False)

    def calcular_resultado_esperado(self, rating_a, rating_b):
        """Probabilidad esperada de victoria de A sobre B (fórmula Elo estándar)."""
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

    def actualizar_rating_elo(self, rating, esperado, resultado, k=20):
        """Nuevo rating tras un partido, dado el resultado esperado vs. el real."""
        return rating + k * (resultado - esperado)

    def procesar_resultado_partido(self, home_team, away_team, home_score, away_score):
        """Actualiza y guarda los ratings de ambos equipos tras un partido."""

        rating_local = self.obtener_rating(home_team)       # valor elo
        rating_visitante = self.obtener_rating(away_team)   # valor elo

        esperado_local = self.calcular_resultado_esperado(rating_local, rating_visitante)
        esperado_visitante = self.calcular_resultado_esperado(rating_visitante, rating_local)

        # PROCESAMIENTO DEL IMPUT de RESULTADO REAL
        if home_score > away_score:
            resultado_local = 1
            resultado_visitante = 0

        elif home_score < away_score:
            resultado_local = 0
            resultado_visitante = 1

        else:
            resultado_local = 0.5
            resultado_visitante = 0.5

        nuevo_local = self.actualizar_rating_elo(rating_local, esperado_local, resultado_local)

        nuevo_visitante = self.actualizar_rating_elo(rating_visitante, esperado_visitante, resultado_visitante)

        self.actualizar_rating(home_team, nuevo_local)
        self.actualizar_rating(away_team, nuevo_visitante)

        self.guardar_ratings()

        return {
            "home_before": round(rating_local, 2),
            "home_after": round(nuevo_local, 2),

            "away_before": round(rating_visitante, 2),
            "away_after": round(nuevo_visitante, 2)}
