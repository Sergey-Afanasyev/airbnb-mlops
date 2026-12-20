import pickle

import numpy as np

from src.pipeline import FEATURES


def test_pipeline_predictions_match_after_pickle(tmp_path, fitted_pipeline, sample_df):
    path = tmp_path / 'model.pkl'

    with path.open('wb') as file:
        pickle.dump(fitted_pipeline, file)

    with path.open('rb') as file:
        loaded_pipeline = pickle.load(file)

    features = sample_df[FEATURES]
    np.testing.assert_allclose(
        fitted_pipeline.predict(features),
        loaded_pipeline.predict(features),
        rtol=0,
        atol=1e-10,
    )
    assert path.is_file()
