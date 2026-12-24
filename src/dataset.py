import pandas as pd
import csv
from pathlib import Path
from models import DatasetRowChurn

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "churn_dataset.csv"

class ReadDatasetChurn():
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df
        self.rows: list[DatasetRowChurn] = [
            DatasetRowChurn(**record)
            for record in df.to_dict(orient="records")
        ]

    @classmethod
    def from_csv(cls, path: Path = DATA_PATH) -> "ReadDatasetChurn":
        if not path.exists():
            raise FileNotFoundError(f"CSV not found: {path}")
        df = pd.read_csv(path)
        return cls(df)

    def preview(self, n: int = 5) -> list[dict]:
        return self.df.head(n).to_dict(orient="records")

    def info(self) -> dict:
        features = [c for c in self.df.columns if c != "churn"]
        churn_dist = {
            int(k): int(v)
            for k, v in self.df["churn"].value_counts().sort_index().items()
        }
        return {
            "rows": int(len(self.df)),
            "columns": int(len(self.df.columns)),
            "features": features,
            "churn_distribution": churn_dist,
        }




    