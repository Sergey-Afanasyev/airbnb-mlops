import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data import S3_BUCKET, S3_KEY, read_s3_csv, split_snapshots
from src.pipeline import FEATURES, TARGET, make_pipeline


def print_metrics(name: str, y_true: pd.Series, y_pred: np.ndarray) -> None:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f'{name}: MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.3f}')


def main() -> None:
    bucket = os.getenv('S3_BUCKET', S3_BUCKET)
    key = os.getenv('S3_KEY', S3_KEY)
    model_path = Path(os.getenv('MODEL_PATH', 'artifacts/model.pkl'))

    print(f'Источник данных: s3://{bucket}/{key}')
    df = read_s3_csv(bucket, key)
    print(f'Загружено строк: {len(df)}')

    train_df, val_df, test_df = split_snapshots(df)

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]
    X_val = val_df[FEATURES]
    y_val = val_df[TARGET]
    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    validation_pipeline = make_pipeline()
    validation_pipeline.fit(X_train, y_train)
    val_pred = validation_pipeline.predict(X_val)
    print_metrics('Validation', y_val, val_pred)

    X_train_final = pd.concat([X_train, X_val], ignore_index=True)
    y_train_final = pd.concat([y_train, y_val], ignore_index=True)

    final_pipeline = make_pipeline()
    final_pipeline.fit(X_train_final, y_train_final)
    test_pred = final_pipeline.predict(X_test)
    print_metrics('Test', y_test, test_pred)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open('wb') as file:
        pickle.dump(final_pipeline, file)

    with model_path.open('rb') as file:
        loaded_pipeline = pickle.load(file)

    np.testing.assert_allclose(
        final_pipeline.predict(X_test.head(5)),
        loaded_pipeline.predict(X_test.head(5)),
        rtol=0,
        atol=1e-10,
    )

    print(f'Модель сохранена: {model_path}')
    print(f'Размер модели: {model_path.stat().st_size / 1024**2:.2f} МБ')
    print('Проверка загрузки модели пройдена')


if __name__ == '__main__':
    main()
