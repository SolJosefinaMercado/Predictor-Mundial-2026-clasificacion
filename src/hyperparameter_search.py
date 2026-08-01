from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score


class HyperparameterSearch:
    """
    Búsqueda de hiperparámetros vía GridSearchCV para los 4 modelos
    de clasificación del proyecto (KNN, Decision Tree, Random Forest,
    XGBoost). Cada método devuelve el mejor estimador entrenado, sus
    mejores hiperparámetros y el accuracy de validación cruzada.
    """

    def __init__(self):
        pass

    # ----------------------------------------------------
    # KNN
    # ----------------------------------------------------
    def buscar_knn(self, X_train, y_train):
        """Grid search de KNN sobre n_neighbors, weights y metric."""

        print('=' * 60)
        print('BUSQUEDA DE HIPERPARAMETROS - KNN')
        print('=' * 60)

        # Modelo base
        modelo = KNeighborsClassifier()

        # Hiperparamentros a evaluar
        parametros = {
            "n_neighbors": [3, 5, 7, 9, 11, 13],

            "weights": ["uniform", "distance"],

            "metric": ["euclidean", "manhattan"]}

        # Grid search
        grid = GridSearchCV(
            estimator=modelo,
            param_grid=parametros,
            scoring='accuracy',
            cv=5,
            n_jobs=-1,
            verbose=1)

        # Entrenamiento
        grid.fit(X_train, y_train)
        print()
        print('=' * 60)
        print('MEJORES HIPERPARAMETROS')
        print('=' * 60)

        for parametro, valor in grid.best_params_.items():
            print(f'{parametro: <20} : {valor}')
        print()
        print(f'Accuracy Cross Validation : {grid.best_score_:.4f}')
        print()

        return grid.best_estimator_, grid.best_params_, grid.best_score_

    # ----------------------------------------------------
    # DECISION TREE
    # ----------------------------------------------------
    def buscar_arbol(self, X_train, y_train):
        """Grid search de Decision Tree sobre profundidad, criterio y splits."""

        print('=' * 60)
        print('BUSQUEDA DE HIPERPARAMETROS - DECISION TREE')
        print('=' * 60)

        modelo = DecisionTreeClassifier(random_state=42)

        parametros = {
            "criterion": ["gini", "entropy"],

            "max_depth": [3, 5, 7, 8, 9, 10, None],

            # Cantidad mínima de muestras que debe tener un nodo para que se le permita dividirse en dos hijos.
            "min_samples_split": [2, 4, 5, 6, 10],

            # Cantidad mínima de muestras que debe tener cada hoja final (nodo terminal).
            "min_samples_leaf": [1, 2, 4],

            # Le da más peso a la clase minoritaria en el cálculo del criterio de división (gini/entropy)
            "class_weight": [None, "balanced"]}

        grid = GridSearchCV(
            estimator=modelo,
            param_grid=parametros,
            scoring='accuracy',
            cv=5,
            n_jobs=-1,
            verbose=1)

        grid.fit(X_train, y_train)
        print()
        print('=' * 60)
        print('MEJORES HIPERPARAMETROS')
        print('=' * 60)

        for parametro, valor in grid.best_params_.items():
            print(f'{parametro: <20} : {valor}')
        print()
        print(f'Accuracy Cross Validation : {grid.best_score_:.4f}')
        print()

        return grid.best_estimator_, grid.best_params_, grid.best_score_

    # ----------------------------------------------------
    # RANDOM FOREST
    # ----------------------------------------------------
    def buscar_random_forest(self, X_train, y_train):
        """Grid search de Random Forest sobre n_estimators, profundidad y features."""

        print('=' * 60)
        print('BUSQUEDA DE HIPERPARAMETROS - RANDOM FOREST')
        print('=' * 60)

        modelo = RandomForestClassifier(random_state=42)

        parametros = {
            "n_estimators": [100, 150, 200],
            "criterion": ["gini", "entropy"],
            "max_depth": [12, 15, 17, None],
            "min_samples_split": [2, 3, 4, 5],
            "min_samples_leaf": [1, 2, 3, 4],

            # Cuántas features se consideran (al azar) en cada división de cada árbol
            # sqrt: usa la raíz cuadrada del total de features
            # log2: usa el logaritmo en base 2 del total. Genera árboles con aún más diversidad entre sí (menos features por división).
            "max_features": ["sqrt", "log2"],
            "class_weight": [None, "balanced"]}

        grid = GridSearchCV(
            estimator=modelo,
            param_grid=parametros,
            scoring='accuracy',
            cv=5,
            n_jobs=-1,
            verbose=1)

        grid.fit(X_train, y_train)
        print()
        print('=' * 60)
        print('MEJORES HIPERPARAMETROS')
        print('=' * 60)

        for parametro, valor in grid.best_params_.items():
            print(f'{parametro: <20} : {valor}')
        print()
        print(f'Accuracy Cross Validation : {grid.best_score_:.4f}')
        print()

        return grid.best_estimator_, grid.best_params_, grid.best_score_

    # ----------------------------------------------------
    # XGBOOST
    # ----------------------------------------------------
    def buscar_xgboost(self, X_train, y_train):
        """Grid search de XGBoost sobre learning_rate, profundidad y regularización."""

        print('=' * 60)
        print('BUSQUEDA DE HIPERPARAMETROS - XGBOOST')
        print('=' * 60)

        modelo = XGBClassifier(
            random_state=42,
            eval_metric='mlogloss')

        parametros = {
            # Cantidad de árboles secuenciales (rondas de boosting).
            # Más rondas → el modelo sigue corrigiendo errores → puede mejorar mucho el accuracy,
            # pero pasado cierto punto empieza a sobreajustar.
            "n_estimators": [50, 100, 150],

            # Igual concepto que en Decision Tree,
            # pero en XGBoost normalmente se usan árboles poco profundos (3-7)
            "max_depth": [5, 7, 9],

            # Cuánto "peso" tiene la corrección de cada árbol nuevo sobre la predicción acumulada.
            # learning_rate bajo + n_estimators alto suele dar los mejores resultados,
            # a costa de tiempo de entrenamiento.
            "learning_rate": [0.01, 0.05, 0.1, 0.3],

            # Fracción de las filas (muestras) del dataset que se usan para entrenar cada árbol de la secuencia (elegidas al azar).
            # < 1.0 introduce aleatoriedad tipo "bagging" dentro del boosting, lo cual reduce overfitting y hace el modelo más robusto.
            "subsample": [0.5, 0.8, 1.0],

            # Fracción de las columnas (features) que se consideran para construir cada árbol
            # Menos columnas por árbol → más diversidad entre árboles → menos overfitting
            "colsample_bytree": [0.5, 0.8, 1.0, 1.2],

            # Penalización mínima de reducción de pérdida requerida para que un nodo se divida.
            # Es un freno adicional a la complejidad: si dividir un nodo no reduce el error lo suficiente, XGBoost prefiere no dividirlo.
            "gamma": [0, 0.1, 0.3, 0.5]}

        grid = GridSearchCV(
            estimator=modelo,
            param_grid=parametros,
            scoring='accuracy',
            cv=5,
            n_jobs=-1,
            verbose=1)

        grid.fit(X_train, y_train)
        print()
        print('=' * 60)
        print('MEJORES HIPERPARAMETROS')
        print('=' * 60)

        for parametro, valor in grid.best_params_.items():
            print(f'{parametro: <20} : {valor}')
        print()
        print(f'Accuracy Cross Validation : {grid.best_score_:.4f}')
        print()

        return grid.best_estimator_, grid.best_params_, grid.best_score_
