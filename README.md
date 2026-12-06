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
