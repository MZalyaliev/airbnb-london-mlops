import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted


class ListingRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, known_model, new_model):
        self.known_model = known_model
        self.new_model = new_model

    def fit(self, X, y):
        features = X.drop(columns="listing_id")
        self.known_ids_ = set(X["listing_id"].dropna())
        self.known_model_ = clone(self.known_model).fit(features, y)
        self.new_model_ = clone(self.new_model).fit(features, y)
        return self

    def predict(self, X):
        check_is_fitted(self, ["known_ids_", "known_model_", "new_model_"])
        seen = X["listing_id"].isin(self.known_ids_).to_numpy()
        features = X.drop(columns="listing_id")
        pred = np.empty(len(X))
        for model, mask in [(self.known_model_, seen), (self.new_model_, ~seen)]:
            if mask.any():
                pred[mask] = model.predict(features.loc[mask])
        return pred
