import pytest
import pandas as pd

from src.pipeline import FEATURES, TARGET, make_pipeline


@pytest.fixture
def sample_df():
    dates = ['2026-03-21'] * 3 + ['2026-06-19'] * 3 + ['2026-09-17'] * 3
    rows = []

    for i, snapshot_date in enumerate(dates):
        rows.append({
            'listing_id': f'{i + 1:04d}',
            'snapshot_date': snapshot_date,
            'price': 80.0 + 25 * i,
            'latitude': 51.45 + 0.01 * i,
            'longitude': -0.15 + 0.01 * i,
            'accommodates': 1 + (i % 4),
            'bathrooms': None if i == 1 else 1.0 + (i % 2),
            'bedrooms': 1 + (i % 3),
            'beds': None if i == 2 else 1 + (i % 3),
            'minimum_nights': 1 + (i % 4),
            'neighbourhood_cleansed': 'Westminster' if i < 3 else 'Camden',
            'property_type': 'Entire rental unit' if i % 2 else 'Private room',
            'room_type': 'Entire home/apt' if i % 2 else 'Private room',
        })

    return pd.DataFrame(rows)


@pytest.fixture
def fitted_pipeline(sample_df):
    train = sample_df.loc[sample_df['snapshot_date'] == '2026-03-21']
    pipeline = make_pipeline()
    pipeline.set_params(
        regressor__n_estimators=5,
        regressor__max_depth=3,
        regressor__min_samples_leaf=1,
        regressor__n_jobs=1,
    )
    pipeline.fit(train[FEATURES], train[TARGET])
    return pipeline
