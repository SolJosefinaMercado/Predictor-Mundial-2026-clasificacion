class MatchSimulator:
    """
    Orquesta una simulación de partido: pide la predicción al
    Predictor, decide qué resultado usar para actualizar el Elo
    (real o estimado), y devuelve todo junto para el logger.
    """

    def __init__(self, predictor, elo_system):
        self.predictor = predictor
        self.elo_system = elo_system

    # =====================================================
    # Simulación
    # =====================================================

    def simular_partido(self, home_team, away_team, modelo=None):
        """Pide al Predictor el resultado de un partido (uno o los 4 modelos)."""

        print("=" * 60)
        print("SIMULACIÓN")
        print("=" * 60)
        print(f"{home_team} ({self.elo_system.obtener_rating(home_team):.2f})")
        print("Versus")
        print(f"{away_team} ({self.elo_system.obtener_rating(away_team):.2f})")

        return self.predictor.predecir_partido(
            home_team,
            away_team,
            modelo=modelo
        )

    # =====================================================
    # Simulación + actualización Elo
    # =====================================================

    def simular_y_actualizar(
        self,
        home_team,
        away_team,
        real_home=None,
        real_away=None,
        modelo_simulacion=None
    ):
        """
        Simula un partido y actualiza el Elo con el resultado real
        (si se lo pasan o lo pide por consola) o con el resultado
        estimado por el modelo (si se está simulando el Mundial con
        un modelo puntual).
        """

        # =====================================================
        # Ejecutar predictor
        # =====================================================

        resultado = self.simular_partido(
            home_team,
            away_team,
            modelo=modelo_simulacion
        )

        # =====================================================
        # Elegir resultado para actualizar Elo
        # =====================================================

        # Antes esto solo funcionaba con "decision_tree" (único
        # modelo que tenía goles esperados). Ahora que
        # GoalsEstimator calcula goles esperados para los 4
        # modelos por igual, cualquier modelo_simulacion puede
        # autocompletar el resultado sin pedir input manual.
        if modelo_simulacion is not None:

            goles = resultado[modelo_simulacion]["goles_esperados"]

            real_home = round(goles["local"])
            real_away = round(goles["visitante"])

            print()
            print("=" * 60)
            print(f"RESULTADO SIMULADO ({modelo_simulacion.upper()})")
            print("=" * 60)
            print(f"{home_team}: {real_home}")
            print(f"{away_team}: {real_away}")

        else:

            if real_home is None:

                print()
                print("=" * 60)
                print("RESULTADO REAL")
                print("=" * 60)

                real_home = int(input(f"Goles {home_team}: "))
                real_away = int(input(f"Goles {away_team}: "))

            else:

                print()
                print("=" * 60)
                print("RESULTADO REAL")
                print("=" * 60)

                print(f"{home_team}: {real_home}")
                print(f"{away_team}: {real_away}")

        # =====================================================
        # Mostrar resultados
        # =====================================================

        print()
        print("=" * 60)
        print("RESULTADOS DE LOS MODELOS")
        print("=" * 60)

        for nombre_modelo, datos in resultado.items():

            print("=" * 60)
            print(nombre_modelo.upper())
            print("=" * 60)

            print(f"Resultado : {datos['resultado']}")

            print("\nProbabilidades")

            for equipo, prob in datos["probabilidades"].items():
                print(f"{equipo:<12}: {prob:.2f}%")

            if datos["goles_esperados"] is not None:

                print("\nGoles esperados")

                print(
                    f"{home_team:<12}: "
                    f"{datos['goles_esperados']['local']:.2f}"
                )

                print(
                    f"{away_team:<12}: "
                    f"{datos['goles_esperados']['visitante']:.2f}"
                )

        # =====================================================
        # Actualizar Elo
        # =====================================================

        rating_local_anterior = self.elo_system.obtener_rating(home_team)
        rating_visitante_anterior = self.elo_system.obtener_rating(away_team)

        self.elo_system.procesar_resultado_partido(
            home_team,
            away_team,
            real_home,
            real_away
        )

        rating_local_nuevo = self.elo_system.obtener_rating(home_team)
        rating_visitante_nuevo = self.elo_system.obtener_rating(away_team)

        print()
        print("=" * 60)
        print("ACTUALIZACIÓN ELO")
        print("=" * 60)

        diferencia_local = rating_local_nuevo - rating_local_anterior
        diferencia_visitante = rating_visitante_nuevo - rating_visitante_anterior

        print(
            f"\n{home_team}\n"
            f"{rating_local_anterior:.2f} → "
            f"{rating_local_nuevo:.2f} "
            f"({diferencia_local:+.2f})"
        )

        print(
            f"\n{away_team}\n"
            f"{rating_visitante_anterior:.2f} → "
            f"{rating_visitante_nuevo:.2f} "
            f"({diferencia_visitante:+.2f})"
        )

        print()
        print("✓ Ratings Elo actualizados correctamente.")

        # =====================================================
        # Salida para logger
        # =====================================================

        return {

            "home_team": home_team,
            "away_team": away_team,

            "real_home": real_home,
            "real_away": real_away,

            "elo_home_before": rating_local_anterior,
            "elo_home_after": rating_local_nuevo,

            "elo_away_before": rating_visitante_anterior,
            "elo_away_after": rating_visitante_nuevo,

            "modelos": resultado

        }
