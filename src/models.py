from pydantic import BaseModel, ConfigDict, Field
from typing import Literal, Dict, Any

class FeatureVectorChurn(BaseModel):
    """Вектор признаков клиента для предсказания."""
    monthly_fee: float
    usage_hours: float
    support_requests: int
    account_age_months: int
    failed_payments: int
    region: str
    device_type: str
    payment_method: str
    autopay_enabled: int


class DatasetRowChurn(FeatureVectorChurn):
    """Строка тренировочного датасета: признаки + целевая переменная."""
    churn: int


class PredictionResponseChurn(BaseModel):
    churn_prediction: int
    churn_probability: float
    probabilities: dict[str, float]
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "churn_prediction": 0,
                "churn_probability": 0.2345,
                "probabilities": {"0": 0.7655, "1": 0.2345},
            }
        }
    )

class TrainingConfigChurn(BaseModel):
    model_type: str
    hyperparameters: dict[str, Any]
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "model_type": "logreg",
                    "hyperparameters": {"C": 1.0, "max_iter": 1000},
                },
                {
                    "model_type": "random_forest",
                    "hyperparameters": {"n_estimators": 200, "max_depth": 10},
                },
            ]
        }
    )


