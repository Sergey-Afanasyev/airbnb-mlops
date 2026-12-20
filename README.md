# Airbnb London MLOps

Учебный проект по дисциплине **ML/DLOps** магистратуры «Аналитика больших данных» НИУ ВШЭ.

Цель - построить воспроизводимый процесс прогнозирования **стоимости аренды жилья в Лондоне за ночь**: от загрузки данных из S3 и обучения модели до запуска HTTP API в Docker.

## Данные

Источник - подготовленный датасет Inside Airbnb London в Yandex Object Storage:

- Bucket: `mlops26-course-bucket`
- Key: `prepared/listings.csv`
- Загрузка: `boto3` напрямую из S3, без ручного скачивания

Исходный файл содержит 20 151 строку и 13 колонок. После удаления 960 полных дубликатов остаётся 19 191 строка. Данные разделяются по дате снимка, а не случайным образом:

| Выборка | Дата снимка | Строк после удаления дубликатов |
|---|---|---:|
| Train | 2026-03-21 | 5 724 |
| Validation | 2026-06-19 | 6 846 |
| Test | 2026-09-17 | 6 621 |

Целевая переменная - `price` (GBP за ночь). Используются 10 признаков: 7 числовых (`latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`) и 3 категориальных (`neighbourhood_cleansed`, `property_type`, `room_type`).

## Модель и результаты

Модель - `RandomForestRegressor` внутри `sklearn.Pipeline`. Предобработка включает заполнение пропусков и кодирование категориальных признаков через `ColumnTransformer` и `OneHotEncoder`.

Сначала модель обучается на мартовском снимке и проверяется на июньском. Затем финальный Pipeline обучается на марте и июне и оценивается на сентябрьском тестовом снимке.

| Метрика | Validation | Test |
|---|---:|---:|
| MAE, GBP | 93.20 | 82.92 |
| RMSE, GBP | 341.86 | 322.74 |
| R² | 0.433 | 0.525 |

Обученный Pipeline сохраняется через `pickle` в `model.pkl` и загружается для предсказаний без повторного обучения.

## Структура проекта

```text
airbnb-mlops/
├── notebooks/
│   ├── 01_training.ipynb     # Загрузка данных, базовая модель и метрики
│   └── 02_pipeline.ipynb     # Pipeline, сохранение и загрузка модели
├── src/
│   ├── data.py               # Загрузка и подготовка данных
│   ├── pipeline.py           # Предобработка и модель
│   └── train.py              # Обучение и сохранение модели
├── api/
│   └── app.py                # FastAPI: /health и /predict
├── docker/
│   ├── Dockerfile.train
│   └── Dockerfile.api
├── compose.yaml
├── requirements.txt
├── request.json              # Пример запроса к API
├── .env.example
└── README.md
```

## Запуск

### Настройка окружения

Необходимы Docker с Docker Compose и ключи доступа к S3. В корне проекта создайте `.env` на основе `.env.example`:

```bash
cp .env.example .env
```

Заполните переменные своими ключами:

```dotenv
access_key=YOUR_ACCESS_KEY_ID
secret_key=YOUR_SECRET_ACCESS_KEY
```

Файл `.env` содержит секреты и не должен попадать в Git.

### Полный запуск: обучение и API

```bash
docker compose up --build
```

Compose последовательно запускает два сервиса:

1. `train` загружает данные из S3, обучает Pipeline, выводит метрики, сохраняет `/models/model.pkl` в именованный Docker volume и завершается с кодом `0`.
2. `api` запускается после успешного завершения `train`, загружает модель из того же volume и принимает запросы на порту `8000`.

Документация API: [http://localhost:8000/docs](http://localhost:8000/docs).

Проверка сервиса:

```bash
curl http://localhost:8000/health
```

Ответ: `{"status":"ok"}`.

Пример предсказания:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @request.json
```

Пример ответа: `{"predicted_price_gbp":407.49}`. Конкретное значение зависит от переданных характеристик жилья и обученной модели.

Для остановки сервисов:

```bash
docker compose down
```

Именованный volume с моделью при этом сохраняется.

### Только Docker Batch

```bash
docker compose up --build train
docker compose ps -a
docker compose run --rm --no-deps train ls -lh /models/model.pkl
```

### Локальное обучение без Docker

В активированном Python-окружении:

```bash
python -m pip install -r requirements.txt
python -m src.train
```

Локальная модель сохраняется в `artifacts/model.pkl`.

## Безопасность

Ключи S3 передаются контейнеру через переменные окружения, а `.env`, данные и обученные `.pkl`-файлы исключены из Git. `.dockerignore` исключает локальные секреты и артефакты из контекста сборки Docker.


## Streamlit - анализ предсказаний

Для анализа результатов модели разработано локальное Streamlit-приложение.

Приложение позволяет:
- Загружать два CSV-файла с предсказаниями
- Просматривать количество объектов и описательные статистики
- Сравнивать распределения предсказанной стоимости аренды
- Анализировать гистограмму и boxplot
- Настраивать верхний процентиль для визуализаций

### Установка зависимостей

Из корня проекта:

```bash
python -m pip install -r requirements-streamlit.txt
```

### Запуск

```bash
python -m streamlit run streamlit_app.py
```

Приложение доступно по адресу http://localhost:8501.

По умолчанию используются CSV из директории `examples/`:
- `predictions_june.csv` - базовая выборка
- `predictions_september.csv` - новая выборка

Вместо них можно загрузить собственные CSV через интерфейс приложения. Для этого необходим числовой столбец с предсказаниями, который можно выбрать после загрузки.

### Обновление примеров

При наличии настроенного доступа к S3 и обученной модели `artifacts/model.pkl` примеры можно сформировать заново:

```bash
python -m scripts.export_predictions
```

Для обычного запуска дашборда доступ к S3 не требуется.
