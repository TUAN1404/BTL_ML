"""Unit tests for app.py prediction contract, boundary handling, and fallback models."""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import app


def test_predict_single_house_rejects_unwrapped_model():
    raw_pipe = Pipeline([("reg", DummyRegressor(strategy="mean"))])
    raw_pipe.fit(pd.DataFrame({"x": [1.0, 2.0]}), np.array([10.0, 20.0]))

    with pytest.raises(ValueError, match="TransformedTargetRegressor"):
        app.predict_single_house(raw_pipe, {"x": 1.0}, ["x"], {"x": "float64"})


def test_predict_single_house_zipcode_int64_and_no_double_expm1():
    df_train = pd.read_csv(app.MARKET_CONFIGS["d1"]["train_path"], nrows=200)
    cfg = app.MARKET_CONFIGS["d1"]
    dtypes_map = {col: df_train[col].dtype for col in cfg["feature_cols"]}

    preprocessor = ColumnTransformer(
        [
            ("num", "passthrough", cfg["num_cols"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["zipcode"]),
        ]
    )
    model = TransformedTargetRegressor(
        regressor=Pipeline([("prep", preprocessor), ("reg", DummyRegressor(strategy="mean"))]),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    model.fit(df_train[cfg["feature_cols"]], df_train[cfg["target_col"]])

    sample_row = df_train[cfg["feature_cols"]].iloc[0].to_dict()
    # Valid zipcode (int64) must not produce an all-zero one-hot vector
    df_coerced = app.coerce_input_dataframe(sample_row, cfg["feature_cols"], dtypes_map)
    assert df_coerced["zipcode"].dtype == np.int64
    ohe = model.regressor_.named_steps["prep"].named_transformers_["cat"]
    encoded_valid = ohe.transform(df_coerced[["zipcode"]])
    assert encoded_valid.sum() == 1.0

    pred_valid = app.predict_single_house(model, sample_row, cfg["feature_cols"], dtypes_map)
    assert pred_valid > 10_000.0
    assert pred_valid < 50_000_000.0

    # Unseen zipcode 99999 must not crash
    unseen_row = dict(sample_row)
    unseen_row["zipcode"] = 99999
    pred_unseen = app.predict_single_house(model, unseen_row, cfg["feature_cols"], dtypes_map)
    assert np.isfinite(pred_unseen) and pred_unseen > 10_000.0


def test_predict_single_house_handles_d1_boundary_values():
    cfg = app.MARKET_CONFIGS["d1"]
    df_test = pd.read_csv(cfg["test_path"])
    dtypes_map = {col: df_test[col].dtype for col in cfg["feature_cols"]}

    model = app.build_ridge_fallback("d1")

    boundary_mask = (
        (df_test["house_age"] == -1)
        | (df_test["bedrooms"] == 0)
        | (df_test["bathrooms"] == 0.0)
        | (df_test["grade"] == 1)
    )
    boundary_rows = df_test[boundary_mask]
    assert not boundary_rows.empty

    for _, row in boundary_rows.head(5).iterrows():
        pred = app.predict_single_house(
            model, row[cfg["feature_cols"]].to_dict(), cfg["feature_cols"], dtypes_map
        )
        assert np.isfinite(pred) and pred > 10_000.0


def test_ridge_fallback_d2_predicts_original_scale():
    cfg = app.MARKET_CONFIGS["d2"]
    df_test = pd.read_csv(cfg["test_path"], nrows=5)
    dtypes_map = {col: df_test[col].dtype for col in cfg["feature_cols"]}

    model = app.build_ridge_fallback("d2")
    pred = app.predict_single_house(
        model, df_test.iloc[0][cfg["feature_cols"]].to_dict(), cfg["feature_cols"], dtypes_map
    )
    assert np.isfinite(pred) and pred > 1.0


def test_compute_prediction_interval_bounds():
    lower, upper = app.compute_prediction_interval(500_000.0, 0.185)
    assert 0.0 <= lower <= 500_000.0 <= upper
