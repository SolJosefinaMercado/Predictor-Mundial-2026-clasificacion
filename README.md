# ⚽ Predictor de Partidos — Mundial 2026

Sistema de predicción de resultados de fútbol que combina un **sistema de rating Elo** con **4 modelos de Machine Learning** (KNN, Decision Tree, Random Forest y XGBoost), pensado para simular el Mundial 2026 partido a partido.

## 📌 Qué hace

Por consola, el sistema permite:

1. **Predecir un partido individual** — elegís local y visitante, y los 4 modelos devuelven en paralelo: probabilidad de victoria/empate/derrota, goles esperados, y la actualización del rating Elo de ambos equipos según el resultado real que cargues.
2. **Simular el Mundial completo**, con dos modos:
   - **Resultados reales FIFA**: recorre el fixture del Mundial con los resultados reales y actualiza el Elo y las métricas de los 4 modelos partido a partido.
   - **Un solo modelo (Decision Tree / Random Forest / XGBoost / KNN)**: el torneo se juega solo — cada modelo estima sus propios goles esperados para decidir el resultado de cada partido y avanzar el Elo, sin necesidad de resultados reales.
3. **Reiniciar el Elo** a sus valores pre-Mundial, para volver a correr una simulación desde cero.

Cada simulación del Mundial exporta un CSV con el detalle completo: resultado, probabilidades y goles esperados de los 4 modelos para cada partido, más la evolución del Elo de ambos equipos.

## 🧠 Metodología

- **Sistema Elo**: rating clásico (K=20), actualizado partido a partido con la fórmula estándar de resultado esperado.
- **4 modelos de clasificación**, entrenados con búsqueda de hiperparámetros vía `GridSearchCV` (validación cruzada, 5 folds):
  - K-Nearest Neighbors
  - Decision Tree
  - Random Forest
  - XGBoost
- **Estimación de goles esperados**: en vez de depender de la estructura interna de un modelo puntual, un estimador basado en vecinos más cercanos (`GoalsEstimator`) busca los partidos históricos más parecidos (por Elo y ranking de ambos equipos) y promedia sus goles reales. Esto permite que **los 4 modelos** —no solo uno— puedan estimar goles y avanzar una simulación completa del torneo sin resultados reales.

## 🗂️ Estructura del proyecto

```
├── main.py                     # Punto de entrada — menú por consola
├── requirements.txt
├── src/
│   ├── config.py                # Rutas del proyecto y columnas de features
│   ├── elo.py                   # Sistema de rating Elo
│   ├── team_repository.py       # Datos estáticos de las selecciones
│   ├── training_repository.py   # Dataset histórico de partidos
│   ├── preprocessing.py         # Separación de features (X) y target (y)
│   ├── hyperparameter_search.py # GridSearchCV para los 4 modelos
│   ├── metrics.py               # Cálculo de accuracy / precision / recall / f1
│   ├── training.py              # Entrenamiento y guardado de los 4 modelos
│   ├── train_pipeline.py        # Pipeline completo de entrenamiento
│   ├── model_loader.py          # Carga de los modelos (.pkl) entrenados
│   ├── goals_estimator.py       # Estimador de goles esperados (k-NN sobre historial)
│   ├── predictor.py             # Arma el partido y ejecuta los modelos
│   ├── simulator.py             # Simula un partido y actualiza el Elo
│   ├── worldcup.py              # Simula el Mundial completo y exporta CSV
│   ├── selector.py              # Selector interactivo de equipos
│   └── logger.py                # Exporta resultados de la simulación a CSV
├── data/
│   ├── raw/                     # Datasets originales (resultados, Elo base, fixture)
│   ├── processed/
│   └── external/
├── outputs/
│   ├── models/                  # Modelos entrenados (.pkl)
│   ├── ratings/                 # Elo en curso (elo_simulation.csv)
│   ├── predictions/             # CSV de salida de las simulaciones
│   └── figures/
└── notebooks/                   # Exploración y análisis
```

## ⚙️ Instalación

```bash
git clone <url-de-tu-repo>
cd <nombre-del-repo>
pip install -r requirements.txt
```

## ▶️ Uso

**1. Entrenar los modelos** (una sola vez, o cuando cambie el dataset):

```bash
python -m src.train_pipeline
```

Esto corre la búsqueda de hiperparámetros para los 4 modelos, calcula sus métricas y los guarda en `outputs/models/`.

**2. Correr el predictor**:

```bash
python main.py
```

```
FOOTBALL MATCH PREDICTOR
============================================================
1 - Predecir un partido
2 - Simular mundial
3 - Reiniciar Elo (volver a valores pre-Mundial)
0 - Salir
```

## 📊 Métricas de los modelos

> Completar esta tabla con los valores reales que devuelve `train_pipeline.py` al entrenar (`accuracy_test`, `precision`, `recall`, `f1` de `metrics.py`) — evaluación por validación cruzada (5-fold) sobre `dataset_training.csv`.

| Modelo | Accuracy (test) | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN | — | — | — | — |
| Decision Tree | — | — | — | — |
| Random Forest | — | — | — | — |
| XGBoost | — | — | — | — |

## 🏆 Evaluación contra el Mundial 2026 real

Además de la validación cruzada de entrenamiento, los 4 modelos ya entrenados se corrieron retroactivamente contra los 104 partidos reales del Mundial 2026 (fase de grupos a la final, `outputs/predictions/worldcup_predictions.csv`), comparando cada predicción contra lo que efectivamente pasó.

| Modelo | Accuracy | F1 (weighted) |
|---|---|---|
| KNN | 0.769 | 0.769 |
| Random Forest | 0.712 | 0.723 |
| XGBoost | 0.702 | 0.716 |
| Decision Tree | 0.663 | 0.624 |

KNN, el más simple de los cuatro, fue el que mejor generalizó. El empate fue la clase más difícil para todos (23% de los partidos): Decision Tree apenas acertó el 12.5% de los empates reales, mientras que KNN llegó al 70.8% de recall en esa clase — el mejor de los cuatro. Detalle completo del análisis y los gráficos en [`docs/linkedin/`](docs/linkedin/).

## 🛠️ Stack

Python · pandas · scikit-learn · XGBoost · questionary · joblib

## 📢 Sobre este proyecto en LinkedIn

Este proyecto se cuenta en dos posteos en LinkedIn: uno general (de qué se trata y qué se aprendió) y uno técnico (feature engineering y entrenamiento). El guion, los apuntes técnicos y los gráficos usados están en [`docs/linkedin/`](docs/linkedin/).

## 🚀 Posibles próximos pasos

- Interfaz web (Flask) sobre este mismo motor de predicción
- Ensemble/votación combinando los 4 modelos en una sola predicción
- Ampliar el dataset histórico con más torneos
