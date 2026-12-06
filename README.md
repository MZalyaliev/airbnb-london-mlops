# Airbnb London MLOps

## О проекте

Прогноз стоимости ночи в Лондоне по расположению и характеристикам жилья. В [ноутбуке обучения](01_training.ipynb) сравниваются медианный прогноз, линейная регрессия и CatBoost. На сентябрьском тесте MAE CatBoost составила £62,37, для объявлений, которых не было в марте, — £86,52.

## Данные

- Источник — Inside Airbnb, Лондон.
- Одна строка — объявление (`listing_id`) на дату снимка (`snapshot_date`). Цена (`price`) указана в фунтах за ночь.
- Обучение — 21 марта 2026 года, валидация — 19 июня, тест — 17 сентября.
- CSV хранится в Yandex Object Storage и читается через `boto3`.

## Структура проекта

```text
airbnb-london-mlops/
├── 01_training.ipynb
├── 02_pipeline.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── model.py
│   └── pipeline.py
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

## Установка

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install boto3==1.37.38 pandas==2.2.3 numpy==2.2.6 \
    scikit-learn==1.6.1 catboost==1.2.8 matplotlib jupyterlab ipykernel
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

[02_pipeline.ipynb](02_pipeline.ipynb) — предобработка признаков и CatBoost в одном `Pipeline`. Обученная модель сохраняется в `artifacts/model.pkl`.

```bash
jupyter lab 02_pipeline.ipynb
```
