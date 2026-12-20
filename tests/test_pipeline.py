import numpy as np


def test_listing_features(pipeline, listings):
    features = pipeline.named_steps["features"].transform(listings)

    assert features.loc[1, "bedrooms"] == 1
    assert features.loc[2, "beds"] == 2
    assert features.loc[2, "guests_per_bed"] == 2
    assert features.loc[3, "bathrooms"] == listings["bathrooms"].median()
    assert np.isclose(features.loc[0, "minimum_nights"], np.log1p(2))
    assert features["distance_to_center"].ge(0).all()


def test_unknown_category(pipeline, listings):
    sample = listings.assign(neighbourhood_cleansed="New district")
    sample.loc[0, "listing_id"] = "new"
    prepared = pipeline[:-1].transform(sample).drop(columns="listing_id")
    predictions = pipeline.predict(sample)

    assert len(prepared) == len(sample)
    assert np.isfinite(prepared.to_numpy(dtype=float)).all()
    assert predictions.shape == (len(sample),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_known_and_new_listings(pipeline, listings):
    sample = listings.iloc[[0, 1, 2]].copy()
    sample.loc[1, "listing_id"] = "new"
    features = pipeline[:-1].transform(sample).drop(columns="listing_id")
    model = pipeline.named_steps["model"].regressor_

    predictions = pipeline.predict(sample)

    known = model.known_model_.predict(features.iloc[[0, 2]])
    new = model.new_model_.predict(features.iloc[[1]])
    np.testing.assert_allclose(predictions[[0, 2]], np.expm1(known))
    np.testing.assert_allclose(predictions[[1]], np.expm1(new))
