# Алгоритм работы сервиса

## 1. Признаки
Числовые: `monthly_fee`, `usage_hours`, `support_requests`, `account_age_months`,
`failed_payments`, `autopay_enabled`.
Категориальные: `region`, `device_type`, `payment_method`.
Целевая: `churn` (0/1).

## 2. Загрузка датасета (`dataset.py`)
- CSV читается в `pandas.DataFrame` (`ReadDatasetChurn.from_csv`).
- Каждая строка валидируется Pydantic-моделью `DatasetRowChurn`.
- Если файла нет — `FileNotFoundError`; пустой датасет или нет `churn` — `400`.

## 3. Подготовка данных (`prepare.py`)
1. Удаляются строки без `churn`.
2. X = все признаки, y = `churn`.
3. Пропуски: числовые — медианой, категориальные — модой (или `"unknown"`).
4. `train_test_split(test_size=0.2, random_state=42, stratify=y)` — стратификация
   сохраняет долю классов в train/test.
5. Проверка: `churn_distribution(y_train)` и `churn_distribution(y_test)` должны
   совпадать по долям.

## 4. Препроцессинг (`logistic_regression.py`)
`ColumnTransformer`:
- **num**: `SimpleImputer(median)` → `StandardScaler()`
- **cat**: `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`

## 5. Обучение
- Модель выбирается по `model_type` через `MODEL_REGISTRY`:
  `logreg` → `LogisticRegression`, `random_forest` → `RandomForestClassifier`.
- Гиперпараметры: дефолты из `DEFAULT_HYPERPARAMETERS` переопределяются
  переданными в `hyperparameters` (`random_state=42` всегда).
- Всё объединено в `Pipeline([("preprocessor", ...), ("model", ...)])`.
- Ошибки (неизвестный тип, лишний гиперпараметр) → `400` с текстом причины.

## 6. Оценка
На тестовой выборке считаются `accuracy` и `f1` (F1 по классу 1 — «уйдёт»).

## 7. Сохранение и загрузка
- После обучения в `models/churn_model.joblib` пишется бандл:
  `{pipeline, metrics, trained_at, model_type, hyperparameters}` (joblib).
- При старте приложения (`lifespan`) бандл читается и кладётся в `_MODEL_STATE`.
- Если файла нет — сервис стартует без модели, `/predict` → `503`.
- Lazy-загрузка (`_ensure_model_loaded`) — страховка на случай, если lifespan
  не сработал.

## 8. Предсказание (`POST /predict`)
- Принимает один `FeatureVectorChurn` или список.
- Строит DataFrame, вызывает `pipeline.predict` и `pipeline.predict_proba`.
- Возвращает для каждого объекта:
  - `churn_prediction` (0/1),
  - `churn_probability` (вероятность класса 1),
  - `probabilities` (`{"0": p0, "1": p1}`).
- Если модель не обучена → `503` с подсказкой вызвать `/model/train`.

## 9. Метрики и статус
`GET /model/status` отдаёт: `is_trained`, `model_type`, `hyperparameters`,
`trained_at`, `metrics`, `model_path`, `model_file_exists`.