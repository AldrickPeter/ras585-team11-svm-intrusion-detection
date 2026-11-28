"""Preprocessing. Always wrap it in a Pipeline with the model so it is fitted
on training data only (no leakage into validation/test)."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def build_preprocessor(X, log_transform: bool = True, min_frequency: float = 0.001):
    """Numeric: (optional) log1p for heavy-tailed byte/packet counts, then standardize.
    Categorical (proto/service/state): one-hot, rare levels pooled, unseen levels ignored.
    SVMs are distance/margin based, so scaling is mandatory, not optional."""
    cat_cols = [c for c in C.CATEGORICAL_COLS if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    num_steps = [("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one"))] if log_transform else []
    num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), num_cols),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=min_frequency), cat_cols),
        ],
        sparse_threshold=0.0,  # dense output; kernel SVC is faster on dense here
    )


def make_model(X, estimator, **prep_kwargs):
    return make_pipeline(build_preprocessor(X, **prep_kwargs), estimator)
