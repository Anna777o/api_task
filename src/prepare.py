import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "churn"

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

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---------- Параметры разбиения ----------
TEST_SIZE = 0.2
RANDOM_STATE = 42


def churn_distribution(y: pd.Series) -> dict[int, int]:
    return {int(k): int(v) for k, v in y.value_counts().sort_index().items()}


def prepare_data(df: pd.DataFrame) -> dict:
    data = df.copy()
    data = data.dropna(subset=[TARGET])

    X = data[ALL_FEATURES].copy()
    y = data[TARGET].astype(int)

    for col in NUMERIC_FEATURES:
        if X[col].isna().any():
            median = X[col].median()
            if pd.isna(median):
                median = 0.0  
            X[col] = X[col].fillna(median)

    for col in CATEGORICAL_FEATURES:
        if X[col].isna().any():
            modes = X[col].mode()
            fill_value = modes.iloc[0] if not modes.empty else "unknown"
            X[col] = X[col].fillna(fill_value)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }