import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted


NUMERIC = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]


class ListingFeatures(TransformerMixin, BaseEstimator):
    @staticmethod
    def _fill_beds(frame):
        X = frame[NUMERIC + CATEGORICAL].copy()
        X["beds"] = X["beds"].fillna(X["bedrooms"])
        X["bedrooms"] = X["bedrooms"].fillna(X["beds"])
        return X

    def fit(self, X, y=None):
        self.medians_ = self._fill_beds(X)[NUMERIC].median()
        return self

    def transform(self, X):
        check_is_fitted(self, "medians_")
        features = self._fill_beds(X).fillna(self.medians_)
        lat = np.radians(features["latitude"])
        lon = np.radians(features["longitude"])
        lat_center, lon_center = np.radians([51.5080, -0.1281])
        a = (
            np.sin((lat - lat_center) / 2) ** 2
            + np.cos(lat) * np.cos(lat_center) * np.sin((lon - lon_center) / 2) ** 2
        )
        features["distance_to_center"] = 6371 * 2 * np.arcsin(np.sqrt(a))
        features["guests_per_bedroom"] = features["accommodates"] / features["bedrooms"].clip(lower=1)
        features["guests_per_bed"] = features["accommodates"] / features["beds"].clip(lower=1)
        features["bathrooms_per_guest"] = features["bathrooms"] / features["accommodates"].clip(lower=1)
        features["minimum_nights"] = np.log1p(features["minimum_nights"])
        features["listing_id"] = X["listing_id"].astype("string")
        return features


def make_encoder():
    return ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         ["neighbourhood_cleansed", "room_type"]),
        ("property", OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist", sparse_output=False),
         ["property_type"]),
    ], remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")
