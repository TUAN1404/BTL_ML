"""Unit tests for main.py orchestration, adapters, schema, and target-scale contract."""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import main


def test_normalize_dataset_name_prevents_duplicate_test_suffix():
    assert main.normalize_dataset_name("King County (USD)", "King County (USD)") == "King County (USD) (Test)"
    assert main.normalize_dataset_name("King County (USD) (Test)", "King County (USD)") == "King County (USD) (Test)"
    assert main.normalize_dataset_name("King County (USD) (Test) (Test)", "King County (USD)") == "King County (USD) (Test)"
    assert main.normalize_dataset_name("Indian Urban (Lakhs) (Test) (Test)", "Indian Urban (Lakhs)") == "Indian Urban (Lakhs) (Test)"


def test_adapt_training_output_supports_standard_and_list_dict():
    df = pd.DataFrame([{"Dataset": "King County (USD)", "Model": "OLS"}])
    pipes = {"OLS": "pipe_obj"}

    out_df, out_pipes = main.adapt_training_output((df, pipes), "mod", "King County (USD)")
    assert len(out_df) == 1
    assert out_pipes == pipes

    list_rows = [{"Dataset": "King County (USD)", "Model": "OLS"}]
    out_df2, out_pipes2 = main.adapt_training_output(list_rows, "mod", "King County (USD)")
    assert len(out_df2) == 1
    assert out_pipes2 == {}

    with pytest.raises(TypeError):
        main.adapt_training_output("invalid", "mod", "King County (USD)")


def test_normalize_results_schema_adds_nan_training_time_and_keeps_cv():
    raw_df = pd.DataFrame(
        [
            {
                "Dataset": "King County (USD) (Test) (Test)",
                "Model": "Ridge Regression (L2)",
                "R2": 0.87,
                "RMSE": 133000.0,
                "RMSLE": 0.185,
                "MAE": 74000.0,
                "MAPE (%)": 13.8,
                "CV R2 (mean)": 0.78,
            }
        ]
    )
    norm_df = main.normalize_results_schema(raw_df, "King County (USD)", "common.models.linear")
    assert list(norm_df.columns[:8]) == main.REQUIRED_COLUMNS
    assert "CV R2 (mean)" in norm_df.columns
    assert norm_df.loc[0, "Dataset"] == "King County (USD) (Test)"
    assert pd.isna(norm_df.loc[0, "Training Time (s)"])


def test_ensure_target_scale_contract_wraps_once_and_predicts_original_scale():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x1": rng.normal(0, 1, size=20)})
    y = np.exp(2.0 + 0.5 * X["x1"].to_numpy()) + 10.0
    df_train = pd.concat([X, pd.Series(y, name="price")], axis=1)

    spec = {"num_cols": ["x1"], "cat_cols": [], "ord_dict": {}, "target_col": "price"}

    raw_pipe = Pipeline([("scaler", StandardScaler()), ("reg", DummyRegressor(strategy="mean"))])
    raw_pipe.fit(X, np.log1p(y))

    wrapped = main.ensure_target_scale_contract(raw_pipe, df_train, spec)
    assert isinstance(wrapped, TransformedTargetRegressor)
    preds = wrapped.predict(X.iloc[:3])
    assert np.all(preds > 10.0)

    # Already wrapped should not be double-wrapped
    same_obj = main.ensure_target_scale_contract(wrapped, df_train, spec)
    assert same_obj is wrapped
    assert not isinstance(same_obj.regressor_, TransformedTargetRegressor)


def test_default_mode_fails_when_required_modules_missing(monkeypatch):
    monkeypatch.setattr(
        main,
        "discover_model_modules",
        lambda: ([], [{"key": "trees", "module_path": "common.models.trees", "label": "Trees", "reason": "missing"}]),
    )
    assert main.main([]) == 1


def test_adapt_training_output_supports_trees_5_tuple():
    df = pd.DataFrame([{"Dataset": "King County (USD) (Test)", "Model": "Random Forest (Tuned)"}])
    pipes = {"Random Forest (Tuned)": "rf_pipe"}
    raw_output = (df, pd.DataFrame(), pd.DataFrame(), pipes, {"meta": 1})

    out_df, out_pipes = main.adapt_training_output(raw_output, "common.models.trees", "King County (USD)")
    assert len(out_df) == 1
    assert out_pipes == pipes


def test_invoke_training_function_adapts_standard_and_extended_signatures():
    seen = {}

    def standard_fn(df_train, df_test, num_cols, cat_cols, ord_dict, target_col, dataset_name):
        seen["standard"] = dataset_name
        return "ok"

    def extended_fn(
        df_train,
        df_test,
        num_cols,
        cat_cols,
        ord_dict,
        target_col,
        dataset_name,
        short_tag,
        unit_label,
        scale_factor,
        figures_dir,
        rf_n_iter=14,
    ):
        seen["extended"] = (dataset_name, short_tag, unit_label, scale_factor, figures_dir, rf_n_iter)
        return "ok"

    spec = main.DATASET_SPECS[0]
    dummy_df = pd.DataFrame()
    assert main.invoke_training_function(standard_fn, dummy_df, dummy_df, spec, "figs") == "ok"
    assert seen["standard"] == "King County (USD)"

    assert main.invoke_training_function(extended_fn, dummy_df, dummy_df, spec, "figs") == "ok"
    assert seen["extended"] == ("King County (USD)", "d1", "Nghìn USD", 1000.0, "figs", 14)


def test_try_generate_plots_calls_metric_and_save_path(monkeypatch, tmp_path):
    calls = []

    class DummyPlots:
        @staticmethod
        def plot_model_comparison(results_df, metric="R2", save_path=None):
            calls.append((metric, save_path))

    monkeypatch.setattr(main.importlib, "import_module", lambda name: DummyPlots())
    monkeypatch.setattr(main, "ROOT_DIR", str(tmp_path))

    df = pd.DataFrame([{"Dataset": "D1", "Model": "M1", "R2": 0.9, "RMSLE": 0.1}])
    main.try_generate_plots(df)

    assert len(calls) == 2
    assert calls[0][0] == "R2" and calls[0][1].endswith("summary_comparison_r2.png")
    assert calls[1][0] == "RMSLE" and calls[1][1].endswith("summary_comparison_rmsle.png")


def test_importing_main_sets_mplbackend_agg():
    import subprocess

    env = os.environ.copy()
    env.pop("MPLBACKEND", None)
    proc = subprocess.run(
        [sys.executable, "-c", "import os, main; print(os.environ.get('MPLBACKEND'))"],
        cwd=ROOT_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "Agg"
