import os

import boto3
import pandas as pd
from dotenv import load_dotenv


S3_BUCKET = 'mlops26-course-bucket'
S3_KEY = 'prepared/listings.csv'

SNAPSHOTS = {
    'train': '2026-03-21',
    'validation': '2026-06-19',
    'test': '2026-09-17',
}

REQUIRED_COLUMNS = {
    'listing_id', 'snapshot_date', 'price',
    'latitude', 'longitude', 'accommodates', 'bathrooms',
    'bedrooms', 'beds', 'minimum_nights',
    'neighbourhood_cleansed', 'property_type', 'room_type',
}


def read_s3_csv(bucket: str = S3_BUCKET, key: str = S3_KEY) -> pd.DataFrame:
    load_dotenv()
    access_key = os.getenv('access_key')
    secret_key = os.getenv('secret_key')

    if not access_key or not secret_key:
        raise ValueError('Не найдены access_key и secret_key в переменных окружения')

    s3 = boto3.client(
        's3',
        endpoint_url='https://storage.yandexcloud.net',
        region_name='ru-central1',
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )

    response = s3.get_object(Bucket=bucket, Key=key)
    try:
        return pd.read_csv(
            response['Body'],
            dtype={'listing_id': 'string'},
            low_memory=False,
        )
    finally:
        response['Body'].close()


def split_snapshots(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    missing_columns = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_columns:
        raise ValueError(f'Отсутствуют колонки: {missing_columns}')

    df_clean = df.drop_duplicates().copy()
    if df_clean.duplicated(['listing_id', 'snapshot_date']).any():
        raise ValueError('Найдены разные записи одного объявления в одном снимке')

    train_df = df_clean.loc[df_clean['snapshot_date'] == SNAPSHOTS['train']].copy()
    val_df = df_clean.loc[df_clean['snapshot_date'] == SNAPSHOTS['validation']].copy()
    test_df = df_clean.loc[df_clean['snapshot_date'] == SNAPSHOTS['test']].copy()

    if len(train_df) + len(val_df) + len(test_df) != len(df_clean):
        raise ValueError('Найдены строки с неожиданной датой snapshot_date')
    if any(frame.empty for frame in (train_df, val_df, test_df)):
        raise ValueError('Одна из временных выборок пуста')

    print(f'Удалено дубликатов: {len(df) - len(df_clean)}')
    print(f'Train: {len(train_df)}; validation: {len(val_df)}; test: {len(test_df)}')
    return train_df, val_df, test_df
