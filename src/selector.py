import questionary


class TeamSelector:
    """Menú interactivo por consola para elegir equipo local y visitante."""

    def __init__(self, team_repository):
        self.team_repository = team_repository

    def seleccionar_equipos(self):
        """
        Muestra dos selectores (local y visitante) con las
        selecciones disponibles. Devuelve (None, None) si el
        usuario cancela la selección.
        """

        equipos = sorted(
            self.team_repository.teams.index.tolist()
        )

        home_team = questionary.select(
            "Seleccione el equipo local:",
            choices=equipos
        ).ask()

        away_team = questionary.select(
            "Seleccione el equipo visitante:",
            choices=equipos
        ).ask()

        return home_team, away_team
