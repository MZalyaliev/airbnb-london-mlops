import pandas as pd
import pytest

from src.pipeline import build_pipeline


@pytest.fixture
def listings():
    return pd.DataFrame({
        "listing_id": ["007", "102", "103", "104", "105", "106"],
        "latitude": [51.51, 51.49, 51.50, 51.54, 51.46, 51.52],
        "longitude": [-0.12, -0.15, -0.16, -0.11, -0.19, -0.14],
        "accommodates": [2, 1, 4, 2, 6, 3],
        "bathrooms": [1, 1, 2, None, 2, 1],
        "bedrooms": [1, None, 2, 1, 3, 2],
        "beds": [1, 1, None, 2, 4, 2],
        "minimum_nights": [2, 1, 4, None, 3, 1],
        "neighbourhood_cleansed": ["Westminster", "Camden", "Hackney"] * 2,
        "property_type": ["Entire rental unit", "Private room in home"] * 3,
        "room_type": ["Entire home/apt", "Private room"] * 3,
    })


@pytest.fixture
def pipeline(listings):
    model = build_pipeline()
    model.set_params(
        model__regressor__known_model__iterations=5,
        model__regressor__known_model__depth=2,
        model__regressor__new_model__iterations=3,
        model__regressor__new_model__depth=2,
    )
    return model.fit(listings, [120, 65, 230, 100, 320, 145])
