import pickle

import numpy as np

from train.train import save_artifacts


def test_saved_pipeline(tmp_path, pipeline, listings):
    path = tmp_path / "model.pkl"
    listings.loc[0, "listing_id"] = "new"
    expected = pipeline.predict(listings)

    save_artifacts(pipeline, {}, path)
    with path.open("rb") as file:
        loaded = pickle.load(file)

    np.testing.assert_array_equal(loaded.predict(listings), expected)
