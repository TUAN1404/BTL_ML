"""Unit tests for scripts/error_analysis.py."""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts import error_analysis


def test_compute_sample_errors_contracts_and_log_clipping():
    df_test = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0],
            "price": [100.0, 200.0, 300.0, 400.0],
        }
    )

    class NegativeRegressor(DummyRegressor):
        def predict(self, X):
            return np.array([-50.0, 150.0, 350.0, 400.0])

    # Wrap with identity func/inverse_func to simulate a TransformedTargetRegressor
    # returning a negative raw prediction to test np.clip(..., 0.0, None) on Log_Error.
    model = TransformedTargetRegressor(
        regressor=Pipeline([("reg", NegativeRegressor(strategy="mean"))]),
        func=lambda y: y,
        inverse_func=lambda y: y,
    )
    model.fit(df_test[["x1"]], df_test["price"])

    err_df = error_analysis.compute_sample_errors(
        model=model,
        df_test=df_test,
        feature_cols=["x1"],
        target_col="price",
    )

    assert list(err_df.columns) == ["x1"] + error_analysis.ERROR_COLUMNS
    assert list(err_df["test_row_index"]) == [0, 1, 2, 3]
    assert np.allclose(err_df["Abs_Error"], np.abs(err_df["Residual"]), atol=1e-6)
    assert np.all(np.isfinite(err_df["Log_Error"]))
    assert np.isclose(err_df.loc[0, "Log_Error"], abs(np.log1p(100.0) - np.log1p(0.0)))


def test_compute_price_segment_summary_produces_4_quartiles():
    df = pd.DataFrame(
        {
            "y_true": np.linspace(100.0, 1000.0, 20),
            "y_pred": np.linspace(110.0, 980.0, 20),
        }
    )
    seg_df = error_analysis.compute_price_segment_summary(df)
    assert len(seg_df) == 4
    assert list(seg_df.columns) == [
        "Segment",
        "count",
        "y_true_min",
        "y_true_max",
        "MAE",
        "RMSE",
        "MAPE (%)",
        "RMSLE",
    ]
    assert seg_df["count"].sum() == 20


def test_pkl_mode_raises_if_missing(monkeypatch, tmp_path):
    monkeypatch.setitem(
        error_analysis.MARKET_CONFIGS["d1"],
        "model_path",
        str(tmp_path / "missing.pkl"),
    )
    with pytest.raises(FileNotFoundError):
        error_analysis.load_model_for_analysis("d1", "pkl")
