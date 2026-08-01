# =====================================
# IMPORTS
# =====================================
from joblib import dump

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from src.metrics import calcular_metricas
from src.hyperparameter_search import HyperparameterSearch

from src.config import (
    MODEL_KNN_FILE,
    MODEL_DECISION_TREE_FILE,
    MODEL_RANDOM_FOREST_FILE,
    MODEL_XGBOOST_FILE,
)
# =====================================
# CLASE
# =====================================
class ModelTrainer:
    """
    Entrena, evalúa y guarda los 4 modelos de clasificación del
    proyecto (KNN, Decision Tree, Random Forest, XGBoost),
    delegando la búsqueda de hiperparámetros a HyperparameterSearch
    y el cálculo de métricas a calcular_metricas().
    """

    def __init__(self,dataset):
        self.models = {}  # Modelos entrenados en memoria 
        self.dataset = dataset
        self.hyperparameter_search = HyperparameterSearch()
# =====================================
# METODO : GUARDAR MODELO 
# =====================================
    def guardar_modelo (self, modelo, ruta): # Guarda un modelo entrenado en disco (.pkl)

        
        ruta.parent.mkdir(parents=True, exist_ok=True)  # Crear directorios si no existen

        # dump toma el objeto del modelo y lo serializa y lo guarda en la ruta
        dump(modelo, ruta)  # Guardar el modelo usando joblib
# ==========================================================
#               METODOS : ENTRENAR MODELO 
# ==========================================================
    def entrenar_knn(self,X_train,y_train,X_test,y_test):

        # seleccion del modelo
        modelo, parametros, score = self.hyperparameter_search.buscar_knn(
            X_train, 
            y_train)

        print(type(modelo))

        # llamado al metodo del modulo metrics
        # devuelve accuracy_train, accuracy_test, precision, recall, f1, n_train, n_test 
        
        metricas = calcular_metricas(modelo,X_train,y_train,X_test,y_test,)

        # entrada al diccionario en memoria 
        self.models['knn'] = modelo

        # guarda modelo en el directorio 
        self.guardar_modelo(modelo, MODEL_KNN_FILE)

        return metricas
# --------------------------------------------------------------------
    def entrenar_decision_tree(self,X_train,y_train,X_test,y_test,):

        # seleccion del modelo
        modelo, parametros, score = self.hyperparameter_search.buscar_arbol(
            X_train, 
            y_train)
        
        print(type(modelo))
        
        metricas = calcular_metricas(modelo,X_train,y_train,X_test,y_test,)
        self.models['decision_tree'] = modelo
        
        self.guardar_modelo(modelo, MODEL_DECISION_TREE_FILE)

        # Nota: antes acá se guardaba un CSV con las hojas del árbol
        # (DECISION_TREE_LEAVES_FILE) para poder estimar goles
        # esperados a partir de este modelo puntual. Ya no hace
        # falta: GoalsEstimator (src/goals_estimator.py) estima
        # goles para los 4 modelos por igual, buscando partidos
        # históricos parecidos en vez de mirar las hojas del árbol.

        return metricas
#---------------------------------------------------------------------
     
    def entrenar_random_forest(self, X_train, y_train, X_test, y_test):

        modelo, parametros, score = self.hyperparameter_search.buscar_random_forest(
            X_train, 
            y_train)
                
        print(type(modelo))
                
        metricas = calcular_metricas(modelo,X_train,y_train,X_test,y_test,)
        self.models['random_forest'] = modelo
                
        self.guardar_modelo(modelo, MODEL_RANDOM_FOREST_FILE)
                
        return metricas
# --------------------------------------------------------------------
    def entrenar_xgboost(self, X_train, y_train, X_test, y_test):

        modelo, parametros, score = self.hyperparameter_search.buscar_xgboost(
            X_train, 
            y_train)
                        
        print(type(modelo))
                        
        metricas = calcular_metricas(modelo,X_train,y_train,X_test,y_test,)
        self.models['xgboost'] = modelo
                        
        self.guardar_modelo(modelo, MODEL_XGBOOST_FILE)
                        
        return metricas
# --------------------------------------------------------------------  
    def entrenar_todos(self,X_train,y_train,X_test,y_test):

        resultados = {}
        # self (busca este otro método que está dentro de mi misma clase)
        resultados['knn'] = self.entrenar_knn(X_train, y_train, X_test, y_test)
        resultados['decision_tree'] = self.entrenar_decision_tree(X_train, y_train, X_test, y_test)
        resultados['random_forest'] = self.entrenar_random_forest(X_train, y_train, X_test, y_test)
        resultados['xgboost'] = self.entrenar_xgboost(X_train, y_train, X_test, y_test)

        # clave : valor
        # 'knn': [Métricas/Resultados de KNN]
        return resultados
# --------------------------------------------------------------------        
