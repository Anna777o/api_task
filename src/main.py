from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException

from dataset import ReadDatasetChurn
from models import FeatureVectorChurn
from prepare import churn_distribution, prepare_data
from logistic_regression import evaluate_model, train_churn_model

app = FastAPI(title="ML Churn Service")
_MODEL: dict = {"pipeline": None}
#lsof -ti :8000 | xargs kill -9

@lru_cache
def get_dataset() -> ReadDatasetChurn:
    return ReadDatasetChurn.from_csv()

@lru_cache
def get_split() -> dict:
    return prepare_data(get_dataset().df)


@app.get("/")
def root():
    return {"message": "ml churn service is running"}


@app.post("/predict")
def predict(payload: FeatureVectorChurn):
    return payload


@app.get("/dataset/preview")
def get_first_n_rows(N: int = 5, dataset: ReadDatasetChurn = Depends(get_dataset)):
    return dataset.preview(N)


@app.get("/dataset/info")
def get_dataset_info(dataset: ReadDatasetChurn = Depends(get_dataset)):
    return dataset.info()


@app.get("/dataset/split-info")
def get_split_info(split: dict = Depends(get_split)):
    X_train = split["X_train"]
    X_test = split["X_test"]
    y_train = split["y_train"]
    y_test = split["y_test"]

    train_dist = churn_distribution(y_train)
    test_dist = churn_distribution(y_test)

    train_total = len(y_train)
    test_total = len(y_test)

    return {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "train_churn_distribution": train_dist,
        "test_churn_distribution": test_dist,
        "train_churn_ratio": {
            str(k): round(v / train_total, 4) for k, v in train_dist.items()
        },
        "test_churn_ratio": {
            str(k): round(v / test_total, 4) for k, v in test_dist.items()
        },
    }

@app.post("/model/train")
def train_model():
    try:
        dataset = get_dataset()
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=f"Dataset not loaded: {e}")
    df = dataset.df
    if df is None or df.empty:
        raise HTTPException(status_code=400, detail="Dataset is empty")

    if "churn" not in df.columns:
        raise HTTPException(status_code=400, detail="Column 'churn' missing in dataset")

    split = prepare_data(df)
    X_train, y_train = split["X_train"], split["y_train"]
    X_test, y_test = split["X_test"], split["y_test"]

    if len(X_train) == 0 or len(X_test) == 0:
        raise HTTPException(status_code=400, detail="Not enough data for train/test split")

    pipeline = train_churn_model(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test)

    _MODEL["pipeline"] = pipeline

    return {
        "status": "trained",
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        **metrics,
    }