from functools import lru_cache
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, HTTPException, Body
from dataset import ReadDatasetChurn
from models import FeatureVectorChurn, PredictionResponseChurn, TrainingConfigChurn
from prepare import churn_distribution, prepare_data
from logistic_regression import evaluate_model, train_churn_model, save_churn_model, load_churn_model
from pathlib import Path
import pandas as pd
from datetime import datetime, timezone


_MODEL: dict = {"pipeline": None}
MODEL_PATH = Path("models/churn_model.joblib")
_MODEL_STATE: dict = {
    "pipeline": None,
    "metrics": None,
    "trained_at": None,
    "model_type": None,
    "hyperparameters": None,
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        bundle = load_churn_model()
        if bundle is not None:
            _MODEL_STATE["pipeline"] = bundle["pipeline"]
            _MODEL_STATE["metrics"] = bundle["metrics"]
            _MODEL_STATE["trained_at"] = bundle["trained_at"]
            print(f"[startup] Model loaded, trained_at={bundle['trained_at']}")
        else:
            print("[startup] No saved model found — starting without model")
    except Exception as e:
        print(f"[startup] Failed to load model: {e}")
    yield

def _ensure_model_loaded() -> None:
    """Если модель в памяти не загружена — пробуем один раз подтянуть с диска."""
    if _MODEL_STATE["pipeline"] is not None:
        return
    try:
        bundle = load_churn_model()
        if bundle is not None:
            _MODEL_STATE["pipeline"] = bundle["pipeline"]
            _MODEL_STATE["metrics"] = bundle["metrics"]
            _MODEL_STATE["trained_at"] = bundle["trained_at"]
    except Exception as e:
        print(f"[lazy-load] Failed to load model: {e}")

app = FastAPI(title="ML Churn Service", lifespan=lifespan)

@lru_cache
def get_dataset() -> ReadDatasetChurn:
    return ReadDatasetChurn.from_csv()

@lru_cache
def get_split() -> dict:
    return prepare_data(get_dataset().df)


@app.get("/")
def root():
    return {"message": "ml churn service is running"}


@app.post("/predict",
    response_model=PredictionResponseChurn | list[PredictionResponseChurn],
    summary="Predict churn for one or many clients",
    responses={
        200: {"description": "Single prediction (for single input) or list of predictions (for batch)"},
        400: {"description": "Empty batch"},
        422: {"description": "Validation error in FeatureVectorChurn"},
        503: {"description": "Model is not trained. Call POST /model/train first."},
    },
)
def predict(
    payload: FeatureVectorChurn | list[FeatureVectorChurn] = Body(
        ...,
        example=
            {
                    "monthly_fee": 59.9,
                    "usage_hours": 120.5,
                    "support_requests": 2,
                    "account_age_months": 14,
                    "failed_payments": 0,
                    "region": "EU",
                    "device_type": "mobile",
                    "payment_method": "card",
                    "autopay_enabled": 1,
            },
    ),
    ):
    _ensure_model_loaded()
    pipeline = _MODEL_STATE["pipeline"]
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model is not trained yet. Call POST /model/train to train it, "
                "then retry this request."
            ),
        )

    is_single = isinstance(payload, FeatureVectorChurn)
    items = [payload] if is_single else payload

    if not items:
        raise HTTPException(status_code=400, detail="Empty batch: no feature vectors provided")

    X = pd.DataFrame([item.model_dump() for item in items])
    preds = pipeline.predict(X)
    probas = pipeline.predict_proba(X)

    classes = [int(c) for c in pipeline.classes_]
    try:
        idx_of_one = classes.index(1)
    except ValueError:
        idx_of_one = 1  

    results = [
        PredictionResponseChurn(
            churn_prediction=int(pred),
            churn_probability=round(float(proba[idx_of_one]), 4),
            probabilities={
                str(c): round(float(p), 4) for c, p in zip(classes, proba)
            },
        )
        for pred, proba in zip(preds, probas)
    ]

    return results[0] if is_single else results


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
def train_model(config: TrainingConfigChurn = Body(...)):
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

    try:
        pipeline, used_params = train_churn_model(
            X_train, y_train,
            model_type=config.model_type,
            hyperparameters=config.hyperparameters,
        )
    except ValueError as e:
        # Неизвестный model_type
        raise HTTPException(status_code=400, detail=str(e))

    metrics = evaluate_model(pipeline, X_test, y_test)
    trained_at = datetime.now(timezone.utc).isoformat()
    save_churn_model(
        pipeline=pipeline,
        metrics=metrics,
        trained_at=trained_at,
        model_type=config.model_type,
        hyperparameters=used_params,
    )

    _MODEL_STATE.update({
        "pipeline": pipeline,
        "metrics": metrics,
        "trained_at": trained_at,
        "model_type": config.model_type,
        "hyperparameters": used_params,
    })

    return {
        "status": "trained",
        "model_type": config.model_type,
        "hyperparameters": used_params,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "trained_at": trained_at,
        "model_path": str(MODEL_PATH),
        **metrics,
    }
    

@app.get("/model/status")
def model_status():
    _ensure_model_loaded()
    return {
        "is_trained": _MODEL_STATE["pipeline"] is not None,
        "model_type": _MODEL_STATE["model_type"],
        "hyperparameters": _MODEL_STATE["hyperparameters"],
        "trained_at": _MODEL_STATE["trained_at"],
        "metrics": _MODEL_STATE["metrics"],
        "model_path": str(MODEL_PATH),
        "model_file_exists": MODEL_PATH.exists(),
    }