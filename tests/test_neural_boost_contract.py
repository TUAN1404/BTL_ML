"""Kiểm thử hợp đồng tích hợp `common/models/neural_boost.py` bằng mock (không tạo file giả trong common/models/)."""

from __future__ import annotations

import os
import sys
import types

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import main as main_mod


def _make_dummy_data():
    df_train = pd.DataFrame(
        {
            "num_a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "cat_b": ["x", "y", "x", "y", "x"],
            "price": [100.0, 200.0, 300.0, 400.0, 500.0],
        }
    )
    df_test = pd.DataFrame(
        {
            "num_a": [2.5, 3.5],
            "cat_b": ["x", "y"],
            "price": [250.0, 350.0],
        }
    )
    spec = {
        "key": "d1",
        "name": "King County (USD)",
        "num_cols": ["num_a"],
        "cat_cols": ["cat_b"],
        "ord_dict": {},
        "target_col": "price",
        "short_tag": "d1",
        "unit_label": "USD",
        "scale_factor": 1.0,
        "rf_n_iter": 2,
    }
    return df_train, df_test, spec


def _make_fitted_plain_pipeline(df_train: pd.DataFrame) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), ["num_a"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["cat_b"]),
        ]
    )
    pipe = Pipeline([("pre", pre), ("reg", Ridge())])
    pipe.fit(df_train[["num_a", "cat_b"]], np.log1p(df_train["price"]))
    return pipe


def test_neural_boost_two_tuple_and_missing_training_time(monkeypatch):
    df_train, df_test, spec = _make_dummy_data()
    pipe = _make_fitted_plain_pipeline(df_train)

    def mock_train(df_tr, df_te, num_cols, cat_cols, ord_dict, target_col, dataset_name):
        results_df = pd.DataFrame(
            [
                {
                    "Dataset": dataset_name,
                    "Model": "XGBoost (Mock)",
                    "R2": 0.91,
                    "RMSE": 10.0,
                    "RMSLE": 0.12,
                    "MAE": 8.0,
                    "MAPE (%)": 5.0,
                }
            ]
        )
        return results_df, {"XGBoost (Mock)": pipe}

    fake_mod = types.ModuleType("common.models.neural_boost")
    fake_mod.train_and_eval_neural_boost_models = mock_train
    monkeypatch.setitem(sys.modules, "common.models.neural_boost", fake_mod)

    available, unavailable = main_mod.discover_model_modules()
    nb_spec = next(item for item in available if item["key"] == "neural_boost")
    assert not any(item["key"] == "neural_boost" for item in unavailable)

    raw_out = main_mod.invoke_training_function(
        nb_spec["train_fn"], df_train, df_test, spec, figures_dir="results/figures"
    )
    res_df, pipelines = main_mod.adapt_training_output(
        raw_out, nb_spec["module_path"], spec["name"]
    )
    norm_df = main_mod.normalize_results_schema(res_df, spec["name"], nb_spec["module_path"])

    assert list(norm_df.columns[:8]) == main_mod.REQUIRED_COLUMNS
    assert norm_df["Dataset"].iloc[0] == "King County (USD) (Test)"
    assert pd.isna(norm_df["Training Time (s)"].iloc[0])
    assert "XGBoost (Mock)" in pipelines


def test_neural_boost_list_of_dicts_output():
    raw_list = [
        {
            "Dataset": "Indian Urban (Lakhs)",
            "Model": "MLPRegressor (Mock)",
            "R2": 0.78,
            "RMSE": 50.0,
            "RMSLE": 0.28,
            "MAE": 25.0,
            "MAPE (%)": 18.0,
            "Training Time (s)": 1.25,
        }
    ]
    res_df, pipelines = main_mod.adapt_training_output(
        raw_list, "common.models.neural_boost", "Indian Urban (Lakhs)"
    )
    norm_df = main_mod.normalize_results_schema(
        res_df, "Indian Urban (Lakhs)", "common.models.neural_boost"
    )
    assert pipelines == {}
    assert norm_df["Dataset"].iloc[0] == "Indian Urban (Lakhs) (Test)"
    assert norm_df["Training Time (s)"].iloc[0] == pytest.approx(1.25)


def test_ensure_target_scale_contract_prevents_double_expm1():
    df_train, df_test, spec = _make_dummy_data()
    plain_pipe = _make_fitted_plain_pipeline(df_train)

    wrapped_once = main_mod.ensure_target_scale_contract(plain_pipe, df_train, spec)
    assert isinstance(wrapped_once, TransformedTargetRegressor)
    assert not isinstance(wrapped_once.regressor_, TransformedTargetRegressor)

    # Gọi lại lần 2 trên đối tượng đã bọc TransformedTargetRegressor không được bọc lồng
    wrapped_twice = main_mod.ensure_target_scale_contract(wrapped_once, df_train, spec)
    assert wrapped_twice is wrapped_once
    preds = wrapped_twice.predict(df_test[["num_a", "cat_b"]])
    assert np.all(preds > 50.0) and np.all(preds < 1000.0)
