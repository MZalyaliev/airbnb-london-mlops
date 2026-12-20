# Airbnb London MLOps

## О проекте

Прогноз стоимости ночи в Лондоне по расположению и характеристикам жилья. В [ноутбуке обучения](01_training.ipynb) сравниваются медианный прогноз, линейная регрессия и CatBoost. На сентябрьском тесте MAE CatBoost составила £62,37, для объявлений, которых не было в марте, – £86,52.

## Данные

- Источник – Inside Airbnb, Лондон.
- Одна строка – объявление (`listing_id`) на дату снимка (`snapshot_date`). Цена (`price`) указана в фунтах за ночь.
- Обучение – 21 марта 2026 года, валидация – 19 июня, тест – 17 сентября.
- CSV хранится в Yandex Object Storage и читается через `boto3`.

## Структура проекта

```text
airbnb-london-mlops/
├── 01_training.ipynb
├── 02_pipeline.ipynb
├── 03_mlflow.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── model.py
│   └── pipeline.py
├── .github/
│   └── workflows/
│       └── tests.yml
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_data.py
│   ├── test_pipeline.py
│   └── test_serialization.py
├── train/
│   ├── train.py
│   ├── requirements.txt
│   └── Dockerfile
├── api/
│   ├── app.py
│   ├── requirements.txt
│   └── Dockerfile
├── compose.yaml
├── pytest.ini
├── requirements-test.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## Стек

| Компонент | Технологии |
|---|---|
| Окружение | Python 3.11, JupyterLab |
| Данные | pandas, NumPy, boto3 |
| Модели | scikit-learn, CatBoost |
| Графики | Matplotlib |
| Эксперименты | MLflow, SQLite |
| Пакетное обучение | Docker Compose |
| API | FastAPI, Uvicorn |
| Тестирование | pytest, HTTPX |

## Установка

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r train/requirements.txt matplotlib jupyterlab ipykernel
```

## Настройка S3

| Переменная | Значение по умолчанию |
|---|---|
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `AWS_DEFAULT_REGION` | `ru-central1` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |

Ключи учебного бакета передаются через переменные окружения.

```bash
export AWS_ACCESS_KEY_ID='<идентификатор ключа>'
export AWS_SECRET_ACCESS_KEY='<секретный ключ>'
jupyter lab 01_training.ipynb
```

## Пайплайн

[02_pipeline.ipynb](02_pipeline.ipynb) – предобработка признаков и CatBoost в одном `Pipeline`. Обученная модель сохраняется в `artifacts/model.pkl`.

```bash
jupyter lab 02_pipeline.ipynb
```

## MLflow

При запуске [03_mlflow.ipynb](03_mlflow.ipynb) MLflow сохраняет результаты экспериментов и обученные модели в `artifacts/mlflow/`.

```bash
python -m pip install mlflow==3.5.1 SQLAlchemy==2.0.44
jupyter lab 03_mlflow.ipynb
```

## Обучение в Docker

Сервис `train` запускает [train/train.py](train/train.py). Ключи S3 берутся из переменных окружения.

```bash
docker compose up --build --exit-code-from train train
```

После обучения `train` завершается с кодом 0. Статус контейнера и лог обучения:

```bash
docker compose ps -a train
docker compose logs train
```

В томе `models` лежат модель (`model.pkl`) и метрики за июнь и сентябрь (`metrics.json`).

```bash
docker compose run --rm --no-deps train cat /models/metrics.json
```

## Docker API

```bash
docker compose up --build --wait
```

`api` стартует после `train` и читает `model.pkl` из тома `models`. Swagger UI – [localhost:8000/docs](http://localhost:8000/docs).

### Проверка готовности

```bash
curl -fsS http://localhost:8000/health
```

```json
{"status":"ok"}
```

### Прогноз цены за ночь, GBP

```bash
curl -fsS http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "listing_id": "2145993",
    "latitude": 51.5111,
    "longitude": -0.19825,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 4,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

```json
{"price_gbp":301.54724309136435}
```

### Остановка

```bash
docker compose down
```

## Тесты

В [tests/](tests/) 12 тестов на подготовку данных, прогнозы пайплайна, сохранение модели и работу API. Для запуска не нужны ключи S3 и Docker.

```bash
python -m pip install -r requirements-test.txt
pytest -q
```

[GitHub Actions](.github/workflows/tests.yml) запускает `pytest` на Python 3.11 при каждом `push` и `pull_request`.
