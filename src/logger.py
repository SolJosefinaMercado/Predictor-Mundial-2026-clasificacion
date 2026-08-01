import pandas as pd
from pathlib import Path


class SimulationLogger:
    """Acumula filas de resultados de una simulación y las exporta a CSV."""

    def __init__(self, output_file):
        self.output_file = Path(output_file)
        self.rows = []

    def registrar(self, fila):
        self.rows.append(fila)

    def reset(self):
        # Vacía las filas acumuladas. Hay que llamarlo antes de
        # cada simulación nueva para que corridas sucesivas en la
        # misma sesión no mezclen sus resultados en el mismo CSV.
        self.rows = []

    def guardar(self):
        df = pd.DataFrame(self.rows)
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output_file, index=False)

        print()
        print("=" * 60)
        print(f"Archivo generado: {self.output_file}")
        print("=" * 60)
