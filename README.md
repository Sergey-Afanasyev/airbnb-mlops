# Airbnb London MLOps

Проект по дисциплине ML/DLOps магистратуры "Аналитика больших данных" НИУ ВШЭ.

## Задача

Разработка воспроизводимого ML-пайплайна для прогнозирования стоимости аренды жилья в Лондоне.

## Источник данных
- S3 bucket: mlops26-course-bucket
- S3 key: prepared/listings.csv



## Docker Batch

Для запуска обучения необходимо создать `.env` по образцу `.env.example` и указать ключи доступа к S3.

```bash
docker compose up --build train
```

Контейнер загружает данные из S3, обучает sklearn Pipeline, вычисляет метрики и сохраняет модель в Docker volume.

Для проверки:

```bash
docker compose ps -a
docker compose run --rm --no-deps train ls -lh /models/model.pkl
```


## Запуск проекта

### Требования

- Docker и Docker Compose
- Доступ к Yandex Object Storage

### Настройка окружения

Создать файл `.env` в корне проекта по образцу `.env.example`:

```env
access_key=YOUR_ACCESS_KEY_ID
secret_key=YOUR_SECRET_ACCESS_KEY
```

Файл `.env` с реальными ключами не добавляется в Git.

### Запуск Docker Compose

Из корневой директории проекта выполнить:

```bash
docker compose up --build
```

Docker Compose запускает два сервиса:

1. `train` - загружает данные из S3, обучает sklearn Pipeline,
   оценивает модель и сохраняет `model.pkl` в общий Docker volume.
2. `api` - после успешного завершения обучения загружает
   сохранённую модель и запускает FastAPI на порту 8000.

Для остановки:

```bash
docker compose down
```

### Проверка API

После запуска доступна документация:

http://localhost:8000/docs

Проверка работоспособности:

```bash
curl http://localhost:8000/health
```

Ответ:

```json
{"status": "ok"}
```

Прогноз стоимости аренды:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @request.json
```

Пример ответа:

```json
{"predicted_price_gbp": 407.49}
```

Входной JSON содержит характеристики объявления: координаты, вместимость, количество комнат и кроватей,  минимальное число ночей, район и тип жилья.

### Локальное обучение

Для запуска обучения без Docker:

```bash
python -m pip install -r requirements.txt
python -m src.train
```

Обученная модель сохраняется в `artifacts/model.pkl`.
