# =====================================
# IMPORTS
# =====================================
from sklearn.neighbors import NearestNeighbors

# =====================================
# CLASE
# =====================================
class GoalsEstimator:
    """
    Estima los goles esperados de un partido buscando, dentro del
    historial de partidos de entrenamiento, los N partidos más
    parecidos según Elo y ranking, y promediando sus goles reales.

    A diferencia de mirar las hojas de un Decision Tree (que solo
    funciona para ese modelo puntual), este método no depende de
    la estructura interna de ningún clasificador: sirve igual para
    KNN, Decision Tree, Random Forest o XGBoost, porque predice
    goles a partir de partidos históricos parecidos, no a partir
    de cómo aprendió el modelo.
    """

    def __init__(self, training_repository, feature_columns, n_vecinos=15):
        self.training_repository = training_repository
        self.feature_columns = feature_columns
        self.n_vecinos = n_vecinos

        self.dataset = None
        self.knn = None

        self._entrenar()

    # --------------------------------------------------
    # Entrena el buscador de partidos parecidos
    # --------------------------------------------------
    def _entrenar(self):

        self.dataset = self.training_repository.obtener_dataset()

        X = self.dataset[self.feature_columns]

        self.knn = NearestNeighbors(n_neighbors=self.n_vecinos)
        self.knn.fit(X)

        print("=" * 60)
        print("GOALS ESTIMATOR")
        print(f"Entrenado sobre {len(self.dataset)} partidos históricos")
        print("=" * 60)

    # --------------------------------------------------
    # Estima los goles esperados de un partido nuevo
    # --------------------------------------------------
    def estimar_goles(self, partido_df):

        _, indices = self.knn.kneighbors(partido_df[self.feature_columns])

        vecinos = self.dataset.iloc[indices[0]]

        return {
            "local": round(vecinos["home_score"].mean(), 2),
            "visitante": round(vecinos["away_score"].mean(), 2),
        }
