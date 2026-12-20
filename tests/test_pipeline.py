import numpy as np

from src.pipeline import FEATURES, make_pipeline


def test_pipeline_has_preprocessing_and_regressor():
    pipeline = make_pipeline()

    assert list(pipeline.named_steps) == ['preprocess', 'regressor']


def test_pipeline_predicts_one_value_per_row(fitted_pipeline, sample_df):
    new_data = sample_df.loc[sample_df['snapshot_date'] == '2026-06-19', FEATURES]

    predictions = fitted_pipeline.predict(new_data)

    assert len(predictions) == len(new_data)
    assert np.isfinite(predictions).all()


def test_pipeline_handles_missing_values_and_new_categories(fitted_pipeline, sample_df):
    new_data = sample_df.loc[sample_df['snapshot_date'] == '2026-09-17', FEATURES].copy()
    new_data.loc[new_data.index[0], 'bathrooms'] = np.nan
    new_data.loc[new_data.index[0], 'neighbourhood_cleansed'] = 'Unknown District'

    predictions = fitted_pipeline.predict(new_data)

    assert predictions.shape == (len(new_data),)
    assert np.isfinite(predictions).all()
