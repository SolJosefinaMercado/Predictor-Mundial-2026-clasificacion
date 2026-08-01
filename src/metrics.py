# =====================================
# IMPORTS
# =====================================
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
# =====================================
# FUNCIONES
# =====================================
def calcular_metricas(modelo, X_train, y_train, X_test, y_test):

    """
    Calcula las métricas de evaluación para un modelo dado.
    Args:
    modelo: El modelo entrenado.
    X_train: Datos de entrenamiento (características).
    y_train: Etiquetas de entrenamiento.
    X_test: Datos de prueba (características).
    y_test: Etiquetas de prueba.
    Returns: dict: Un diccionario con las métricas calculadas.
    """
    
    # . 
    # El modelo procesa estas características y genera sus predicciones, 
    # las cuales se guardan en pred_train
    pred_train = modelo.predict(X_train)

    # datos de prueba (X_test), que son datos que el modelo nunca ha visto antes. 
    # El modelo genera sus predicciones y las guarda en pred_test
    pred_test = modelo.predict(X_test)

    # toma las respuestas reales de entrenamento y las compara con las pred del modelo 
    # train = examen de practica
    accuracy_train = accuracy_score(y_train, pred_train)

    # test examen real 
    accuracy_test = accuracy_score(y_test, pred_test)

    # compara la realidad (y_test) contra lo que el modelo predijo (pred_test)
    # average = weighted le da más peso a la clase que tenga más muestras. 
    # Asi el resultado final representa de manera justa la realidad de tus datos 
    # (mas muestras victorias locales)
    
    # De todos los que el modelo predijo como positivos, 
    # ¿cuántos eran realmente positivos? (Evita falsos positivos)
    precision = precision_score(y_test, pred_test, average="weighted", zero_division=0)

    # De todos los casos positivos reales que existían, 
    # ¿cuántos logró encontrar el modelo? (Evita falsos negativos) 
    recall = recall_score(y_test, pred_test, average="weighted", zero_division=0)

    # (media armónica) entre precision y recall
    f1 = f1_score(y_test, pred_test, average="weighted", zero_division=0)
   

    return {
       "accuracy_train": accuracy_train,
       "accuracy_test": accuracy_test,
       "precision": precision,
       "recall": recall,
       "f1": f1,
       "n_train": len(X_train),
       "n_test": len(X_test)
   }