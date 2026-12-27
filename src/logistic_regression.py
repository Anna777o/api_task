from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
from sklearn.ensemble import RandomForestClassifier
from pathlib import Path
from typing import Literal, Dict, Any
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"

NUMERIC_FEATURES = [
    "monthly_fee",
    "usage_hours",
    "support_requests",
    "account_age_months",
    "failed_payments",
    "autopay_enabled",       
]

CATEGORICAL_FEATURES = [
    "region",
    "device_type",
    "payment_method",
]
MODEL_REGISTRY: dict[str, type] = {
    "logreg": LogisticRegression,
    "random_forest": RandomForestClassifier,
}


DEFAULT_HYPERPARAMETERS: dict[str, dict[str, Any]] = {
    "logreg": {"max_iter": 1000, "random_state": 42},
    "random_forest": {"n_estimators": 100, "random_state": 42},
}

def build_preprocessor() -> ColumnTransformer:
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(transformers=[
        ("num", num_transformer, NUMERIC_FEATURES),
        ("cat", cat_transformer, CATEGORICAL_FEATURES),
    ])

def build_model(model_type: str, hyperparameters: dict[str, Any] | None = None):
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_type {model_type!r}. "
            f"Supported: {sorted(MODEL_REGISTRY)}"
        )
    cls = MODEL_REGISTRY[model_type]

    params: dict[str, Any] = dict(DEFAULT_HYPERPARAMETERS.get(model_type, {}))
    if hyperparameters:
        params.update(hyperparameters)

    try:
        model = cls(**params)
    except TypeError as e:
        raise ValueError(
            f"Invalid hyperparameters for {model_type!r}: {e}"
        ) from e

    return model, params

def build_pipeline(model_type: str = "logreg", hyperparameters: dict[str, Any] | None = None):
    model, used_params = build_model(model_type, hyperparameters)
    pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("model", model),
    ])
    return pipeline, used_params


def train_churn_model(
    X_train,
    y_train,
    model_type: str = "logreg",
    hyperparameters: dict[str, Any] | None = None,
):
    pipeline, used_params = build_pipeline(model_type, hyperparameters)
    pipeline.fit(X_train, y_train)
    return pipeline, used_params



def evaluate_model(pipeline: Pipeline, X_test, y_test) -> dict:
    preds = pipeline.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
    }


def save_churn_model(
    pipeline: Pipeline,
    metrics: dict,
    trained_at: str,
    model_type: str,
    hyperparameters: dict[str, Any],
    filepath: Path = MODEL_PATH,
) -> None:
    """Сохраняет pipeline + метаданные одним файлом (бандл через joblib)."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "metrics": metrics,
            "trained_at": trained_at,
            "model_type": model_type,
            "hyperparameters": hyperparameters,
        },
        path,
    )


def load_churn_model(filepath: Path = MODEL_PATH) -> dict | None:
    path = Path(filepath)
    if not path.exists():
        return None
    bundle = joblib.load(path)
    bundle.setdefault("model_type", "logreg")
    bundle.setdefault("hyperparameters", {})
    return bundle