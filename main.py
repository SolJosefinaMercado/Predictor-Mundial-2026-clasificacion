from src.elo import EloSystem
from src.team_repository import TeamRepository
from src.model_loader import ModelLoader
from src.predictor import Predictor
from src.simulator import MatchSimulator
from src.training_repository import TrainingRepository
from src.selector import TeamSelector
from src.worldcup import WorldCupSimulator, WorldCupRepository


# =====================================
# MENÚ PRINCIPAL
# =====================================
def mostrar_menu():

    print("=" * 60)
    print("FOOTBALL MATCH PREDICTOR")
    print("=" * 60)
    print("1 - Predecir un partido")
    print("2 - Simular mundial")
    print("3 - Reiniciar Elo (volver a valores pre-Mundial)")
    print("0 - Salir")
    print()

    return input("Seleccione una opción: ")
# =====================================
# MENÚ SIMULACIÓN MUNDIAL
# =====================================

def mostrar_menu_simulacion():

    print("=" * 60)
    print("SIMULAR MUNDIAL")
    print("=" * 60)
    print("1 - Resultados reales FIFA (4 algoritmos)")
    print("2 - Decision Tree (predicción de goles)")
    print("3 - Random Forest (predicción de goles)")
    print("4 - XGBoost (predicción de goles)")
    print("5 - KNN (predicción de goles)")
    print()

    return input("Seleccione una opción: ")
# =====================================
# MAIN
# =====================================

def main():

    # =====================================
    # Inicialización
    # =====================================
    elo = EloSystem()

    repository = TeamRepository()

    training_repository = TrainingRepository()

    loader = ModelLoader()
    loader.cargar_todos()

    selector = TeamSelector(repository)

    predictor = Predictor(
        elo_system=elo,
        team_repository=repository,
        training_repository=training_repository,
        model_loader=loader
    )

    simulator = MatchSimulator(
        predictor=predictor,
        elo_system=elo
    )

    world_cup_repository = WorldCupRepository()

    world_cup = WorldCupSimulator(simulator=simulator, repository=world_cup_repository)


# =====================================
# MENÚ
# =====================================
    while True:
        opcion = mostrar_menu()
# =====================================
# OPCIÓN 1
# Predicción de un partido
# =====================================
        if opcion == '1':
            home_team, away_team = selector.seleccionar_equipos()

            # Si el usuario cancela el selector (Ctrl+C / Esc),
            # questionary devuelve None en vez de un nombre de
            # equipo. Sin este chequeo, el programa sigue adelante
            # y se cae más abajo con un error confuso.
            if home_team is None or away_team is None:
                print("\nSelección cancelada.")
                continue

            simulator.simular_y_actualizar(home_team, away_team)

            input("\nPresione ENTER para volver al menú...")
# =====================================
# OPCIÓN 2
# Elo
# =====================================
        elif opcion == '2':

            opcion_modelo = mostrar_menu_simulacion()

            modelos = {
                '1': None,
                '2': 'decision_tree',
                '3': 'random_forest',
                '4': 'xgboost',
                '5': 'knn'}

            if opcion_modelo not in modelos:
                print("\nOpción inválida.")
                continue

            modelo = modelos[opcion_modelo]

            print('=' * 100)
            print('Simulacion en curso 🏆')
            print('=' * 100)

            world_cup.simular_mundial(modelo_simulacion=modelo)

            input('presione enter para volver al manú...')
# =====================================
# OPCIÓN 3
# Reiniciar Elo
# =====================================
        elif opcion == '3':
            confirmacion = input(
                "\n¿Seguro que querés reiniciar el Elo a valores "
                "pre-Mundial? Esto borra el progreso de simulaciones "
                "anteriores (s/n): "
            )

            if confirmacion.strip().lower() == 's':
                elo.reiniciar_ratings()
            else:
                print("\nOperación cancelada.")

            input("\nPresione ENTER para volver al menú...")
# =====================================
# OPCIÓN 0
# =====================================
        elif opcion == '0':
            print("\nHasta luego. Argentina siempre #1, aguante Messi")

            break
# =====================================
# EJECUCIÓN
# =====================================
if __name__ == "__main__":
    main()
