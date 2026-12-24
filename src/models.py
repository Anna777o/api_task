from pydantic import BaseModel

class FeatureVectorChurn(BaseModel):
    """Вектор признаков клиента для предсказания оттока."""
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
