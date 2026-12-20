import numpy as np
from catboost import CatBoostRegressor
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from src.model import ListingRegressor
from src.preprocessing import ListingFeatures, make_encoder


def build_pipeline(*, known_depth=10, new_depth=6):
    known = CatBoostRegressor(
        iterations=4000, depth=known_depth, learning_rate=0.1,
        random_seed=42, thread_count=2, verbose=False, allow_writing_files=False,
    )
    new = clone(known).set_params(iterations=300, depth=new_depth, learning_rate=0.05)
    return Pipeline([
        ("features", ListingFeatures()),
        ("prepare", make_encoder()),
        ("model", TransformedTargetRegressor(
            regressor=ListingRegressor(known, new),
            func=np.log1p, inverse_func=np.expm1,
        )),
    ])
