# ML Churn Service

Сервис предсказания оттока клиентов (churn) на FastAPI.
Обучает модель по CSV-датасету, сохраняет её на диск, отдаёт предсказания по HTTP.

## Стек
- Python 3.12+
- FastAPI + Uvicorn
- scikit-learn, pandas, joblib

## Структура
```
api_task/
├── data/churn_dataset.csv     # тренировочный датасет
├── models/churn_model.joblib  # сохранённая модель (создаётся при обучении)
├── src/
│   ├── main.py                # FastAPI-приложение и эндпоинты
│   ├── models.py              # Pydantic-схемы
│   ├── dataset.py             # чтение и превью CSV
│   ├── prepare.py             # подготовка данных и train/test split
│   └── logistic_regression.py # препроцессинг, фабрика моделей, обучение, save/load
├── tests/
└── requirements.txt
```

## Установка и запуск
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m uvicorn main:app --reload --app-dir src
```
Сервис: http://127.0.0.1:8000, документация: http://127.0.0.1:8000/docs

## Эндпоинты
| Метод | Путь | Назначение |
|---|---|---|
| GET  | `/` | health-check |
| GET  | `/dataset/preview?N=5` | первые N строк датасета |
| GET  | `/dataset/info` | размеры, признаки, распределение churn |
| GET  | `/dataset/split-info` | размеры train/test и распределение классов |
| POST | `/model/train` | обучение модели (`{"model_type": "logreg"\|"random_forest", "hyperparameters": {...}}`) |
| GET  | `/model/status` | обучена ли модель, тип, гиперпараметры, метрики |
| POST | `/predict` | предсказание для одного объекта или батча |

## Пример
```bash
# обучить
curl -X POST http://127.0.0.1:8000/model/train \
  -H "Content-Type: application/json" \
  -d '{"model_type": "logreg", "hyperparameters": {"C": 1.0}}'

# предсказать
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"monthly_fee": 59.9, "usage_hours": 120.5, "support_requests": 2,
       "account_age_months": 14, "failed_payments": 0, "region": "EU",
       "device_type": "mobile", "payment_method": "card", "autopay_enabled": 1}'
```

## Модель
- Препроцессинг: `SimpleImputer` + `StandardScaler` (числовые), `SimpleImputer` + `OneHotEncoder` (категориальные).
- Модели: `LogisticRegression` (`logreg`), `RandomForestClassifier` (`random_forest`).
- Модель + метрики + метаданные сохраняются в `models/churn_model.joblib` и подгружаются при старте.