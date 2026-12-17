"""Main training orchestration script for the Real Estate ML project.

Coordinates data loading, model module discovery/execution, result schema
normalization, summary export (`results/summary_comparison.csv`), optional
plotting, and best-model serialization (`--save-best-models`).
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import re
import sys
from typing import Any

# Đặt backend Agg trước khi bất kỳ module nào import matplotlib/pyplot (tránh lỗi TkAgg trên Windows)
os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.utils.validation import check_is_fitted

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from common.metrics import print_metrics_table
from d1.config_d1 import CAT as CAT_D1, NUM as NUM_D1, ORD as ORD_D1, TARGET as TARGET_D1
from d2.config_d2 import CAT as CAT_D2, NUM as NUM_D2, ORD as ORD_D2, TARGET as TARGET_D2

REQUIRED_COLUMNS = [
    "Dataset",
    "Model",
    "R2",
    "RMSE",
    "RMSLE",
    "MAE",
    "MAPE (%)",
    "Training Time (s)",
]
CORE_METRIC_COLUMNS = ["R2", "RMSE", "RMSLE", "MAE", "MAPE (%)"]
PREFERRED_OPTIONAL_COLUMNS = ["CV R2 (mean)", "CV RMSLE (mean)", "Best Alpha"]

DATASET_SPECS = [
    {
        "key": "d1",
        "name": "King County (USD)",
        "canonical_test_name": "King County (USD) (Test)",
        "train_path": os.path.join(ROOT_DIR, "data", "processed", "d1_train.csv"),
        "test_path": os.path.join(ROOT_DIR, "data", "processed", "d1_test.csv"),
        "num_cols": NUM_D1,
        "cat_cols": CAT_D1,
        "ord_dict": ORD_D1,
        "target_col": TARGET_D1,
        "best_model_filename": "d1_best_pipeline.pkl",
        "short_tag": "d1",
        "unit_label": "Nghìn USD",
        "scale_factor": 1000.0,
        "rf_n_iter": 14,
    },
    {
        "key": "d2",
        "name": "Indian Urban (Lakhs)",
        "canonical_test_name": "Indian Urban (Lakhs) (Test)",
        "train_path": os.path.join(ROOT_DIR, "data", "processed", "d2_train.csv"),
        "test_path": os.path.join(ROOT_DIR, "data", "processed", "d2_test.csv"),
        "num_cols": NUM_D2,
        "cat_cols": CAT_D2,
        "ord_dict": ORD_D2,
        "target_col": TARGET_D2,
        "best_model_filename": "d2_best_pipeline.pkl",
        "short_tag": "d2",
        "unit_label": "Lakhs INR",
        "scale_factor": 1.0,
        "rf_n_iter": 12,
    },
]

MODEL_MODULE_SPECS = [
    {
        "key": "linear",
        "module_path": "common.models.linear",
        "label": "Baseline Linear Models (OLS, Ridge, Lasso)",
        "candidate_funcs": ["train_and_eval_linear_models"],
        "required": True,
    },
    {
        "key": "trees",
        "module_path": "common.models.trees",
        "label": "Tree-based Models (Decision Tree, Random Forest)",
        "candidate_funcs": ["train_and_eval_tree_models", "train_and_eval_trees"],
        "required": True,
    },
    {
        "key": "neural_boost",
        "module_path": "common.models.neural_boost",
        "label": "Advanced Models (MLPRegressor, XGBoost/LightGBM)",
        "candidate_funcs": [
            "train_and_eval_neural_boost_models",
            "train_and_eval_advanced_models",
            "train_and_eval_neural_boost",
        ],
        "required": True,
    },
]


def normalize_dataset_name(raw_name: Any, fallback_base_name: str) -> str:
    """Normalize dataset label to '<Base> (Test)' without duplicated '(Test)'."""
    text = str(raw_name).strip() if pd.notna(raw_name) else fallback_base_name
    base = re.sub(r"(?:\s*\(Test\))+$", "", text).strip()
    if "king county" in base.lower():
        return "King County (USD) (Test)"
    if "indian urban" in base.lower():
        return "Indian Urban (Lakhs) (Test)"
    fallback_base = re.sub(r"(?:\s*\(Test\))+$", "", fallback_base_name).strip()
    return f"{base or fallback_base} (Test)"


def discover_model_modules() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Discover available model modules and record missing/invalid ones."""
    available: list[dict[str, Any]] = []
    unavailable: list[dict[str, str]] = []

    for spec in MODEL_MODULE_SPECS:
        try:
            module = importlib.import_module(spec["module_path"])
        except (ImportError, ModuleNotFoundError) as exc:
            unavailable.append(
                {
                    "key": spec["key"],
                    "module_path": spec["module_path"],
                    "label": spec["label"],
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        train_fn = None
        for func_name in spec["candidate_funcs"]:
            candidate = getattr(module, func_name, None)
            if callable(candidate):
                train_fn = candidate
                break

        if train_fn is None:
            unavailable.append(
                {
                    "key": spec["key"],
                    "module_path": spec["module_path"],
                    "label": spec["label"],
                    "reason": (
                        "Module imported but no valid training function found "
                        f"(expected one of {spec['candidate_funcs']})."
                    ),
                }
            )
            continue

        available.append({**spec, "train_fn": train_fn})

    return available, unavailable


def _coerce_results_df(raw_results: Any, module_path: str, dataset_name: str) -> pd.DataFrame:
    """Convert raw results (DataFrame or list[dict]) into a DataFrame copy."""
    if isinstance(raw_results, list):
        if not all(isinstance(item, dict) for item in raw_results):
            raise TypeError(
                f"{module_path} ({dataset_name}) returned a list with non-dict items."
            )
        return pd.DataFrame(raw_results)
    if isinstance(raw_results, pd.DataFrame):
        return raw_results.copy()
    raise TypeError(
        f"{module_path} ({dataset_name}) returned invalid results type: "
        f"{type(raw_results).__name__}"
    )


def adapt_training_output(
    raw_output: Any,
    module_path: str,
    dataset_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize module return value into (results_df, trained_pipelines)."""
    if isinstance(raw_output, tuple) and len(raw_output) == 2:
        raw_results, raw_pipelines = raw_output
        results_df = _coerce_results_df(raw_results, module_path, dataset_name)
        if not isinstance(raw_pipelines, dict):
            raise TypeError(
                f"{module_path} ({dataset_name}) returned invalid trained_pipelines type: "
                f"{type(raw_pipelines).__name__}"
            )
        return results_df, dict(raw_pipelines)

    # Support 5-tuple from common/models/trees.py:
    # (results_df, curve_df, imp_agg_df, trained_pipelines, meta)
    if isinstance(raw_output, tuple) and len(raw_output) == 5:
        raw_results, _, _, raw_pipelines, _ = raw_output
        results_df = _coerce_results_df(raw_results, module_path, dataset_name)
        if not isinstance(raw_pipelines, dict):
            raise TypeError(
                f"{module_path} ({dataset_name}) returned invalid trained_pipelines type at index 3: "
                f"{type(raw_pipelines).__name__}"
            )
        return results_df, dict(raw_pipelines)

    if isinstance(raw_output, list):
        if not all(isinstance(item, dict) for item in raw_output):
            raise TypeError(
                f"{module_path} ({dataset_name}) returned a list with non-dict items."
            )
        return pd.DataFrame(raw_output), {}

    raise TypeError(
        f"{module_path} ({dataset_name}) returned unsupported output structure: "
        f"{type(raw_output).__name__}. Expected (results_df, trained_pipelines), "
        "5-tuple, or list[dict]."
    )


def invoke_training_function(
    train_fn: Any,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    ds_spec: dict[str, Any],
    figures_dir: str,
) -> Any:
    """Invoke a model module's training function, adapting extra metadata parameters if required."""
    base_args = (
        df_train,
        df_test,
        ds_spec["num_cols"],
        ds_spec["cat_cols"],
        ds_spec["ord_dict"],
        ds_spec["target_col"],
        ds_spec["name"],
    )
    sig = inspect.signature(train_fn)
    optional_pool = {
        "short_tag": ds_spec["short_tag"],
        "unit_label": ds_spec["unit_label"],
        "scale_factor": ds_spec["scale_factor"],
        "figures_dir": figures_dir,
        "rf_n_iter": ds_spec["rf_n_iter"],
    }
    extra_kwargs = {
        k: v for k, v in optional_pool.items() if k in sig.parameters
    }
    return train_fn(*base_args, **extra_kwargs)


def normalize_results_schema(
    df: pd.DataFrame,
    dataset_base_name: str,
    module_path: str,
) -> pd.DataFrame:
    """Validate required columns, normalize Dataset names, and handle missing Training Time."""
    normalized = df.copy()

    missing_core = [
        col for col in REQUIRED_COLUMNS if col != "Training Time (s)" and col not in normalized.columns
    ]
    if missing_core:
        raise ValueError(
            f"{module_path} ({dataset_base_name}) output is missing required columns: {missing_core}"
        )

    if "Training Time (s)" not in normalized.columns:
        normalized["Training Time (s)"] = np.nan

    normalized["Dataset"] = normalized["Dataset"].apply(
        lambda val: normalize_dataset_name(val, dataset_base_name)
    )

    extra_cols = [col for col in normalized.columns if col not in REQUIRED_COLUMNS]
    ordered_optional = [col for col in PREFERRED_OPTIONAL_COLUMNS if col in extra_cols]
    remaining_extra = [col for col in extra_cols if col not in ordered_optional]
    return normalized[REQUIRED_COLUMNS + ordered_optional + remaining_extra]


def check_metric_validity(summary_df: pd.DataFrame) -> None:
    """Log any NaN or infinite values in metric columns."""
    for col in CORE_METRIC_COLUMNS:
        series = pd.to_numeric(summary_df[col], errors="coerce")
        nan_mask = series.isna()
        inf_mask = np.isinf(series.fillna(0.0))
        if nan_mask.any() or inf_mask.any():
            bad_rows = summary_df.loc[nan_mask | inf_mask, ["Dataset", "Model"]].to_dict("records")
            print(f"[WARNING] Column '{col}' contains NaN/inf values in rows: {bad_rows}")

    if summary_df["Training Time (s)"].isna().any():
        missing_time_count = int(summary_df["Training Time (s)"].isna().sum())
        print(
            f"[INFO] 'Training Time (s)' is NaN for {missing_time_count} row(s) "
            "(module did not report per-model training time)."
        )


def load_datasets() -> dict[str, dict[str, pd.DataFrame]]:
    """Load processed train and test DataFrames for all configured datasets."""
    loaded: dict[str, dict[str, pd.DataFrame]] = {}
    for spec in DATASET_SPECS:
        for split_name, path in [("train", spec["train_path"]), ("test", spec["test_path"])]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Missing processed dataset file for {spec['name']} ({split_name}): {path}"
                )
        loaded[spec["key"]] = {
            "train": pd.read_csv(spec["train_path"]),
            "test": pd.read_csv(spec["test_path"]),
        }
    return loaded


def ensure_target_scale_contract(
    pipeline: Any,
    df_train: pd.DataFrame,
    spec: dict[str, Any],
) -> TransformedTargetRegressor:
    """Ensure pipeline is wrapped in TransformedTargetRegressor(log1p/expm1) and fitted."""
    if isinstance(pipeline, TransformedTargetRegressor):
        check_is_fitted(pipeline)
        return pipeline

    feature_cols = spec["num_cols"] + spec["cat_cols"] + list(spec["ord_dict"].keys())
    X_train = df_train[feature_cols]
    y_train = df_train[spec["target_col"]]

    wrapped = TransformedTargetRegressor(
        regressor=clone(pipeline),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    wrapped.fit(X_train, y_train)
    return wrapped


def save_best_models(
    summary_df: pd.DataFrame,
    pipelines_by_dataset: dict[str, dict[str, Any]],
    loaded_data: dict[str, dict[str, pd.DataFrame]],
) -> None:
    """Select the lowest-RMSLE valid pipeline per dataset and save to models/."""
    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    metadata: dict[str, dict[str, Any]] = {}

    for spec in DATASET_SPECS:
        canonical_name = spec["canonical_test_name"]
        ds_rows = summary_df[summary_df["Dataset"] == canonical_name].copy()
        ds_pipelines = pipelines_by_dataset.get(spec["key"], {})

        if ds_rows.empty:
            print(f"[WARNING] No evaluation rows found for {canonical_name}; skipping model save.")
            continue

        ds_rows["RMSLE_num"] = pd.to_numeric(ds_rows["RMSLE"], errors="coerce")
        valid_rows = ds_rows[
            ds_rows["RMSLE_num"].notna()
            & np.isfinite(ds_rows["RMSLE_num"])
            & ds_rows["Model"].isin(ds_pipelines.keys())
        ]

        if valid_rows.empty:
            print(
                f"[WARNING] No valid fitted pipeline with finite RMSLE for {canonical_name}; "
                "not saving a placeholder file."
            )
            continue

        best_row = valid_rows.sort_values("RMSLE_num", ascending=True).iloc[0]
        best_model_name = str(best_row["Model"])
        best_rmsle = float(best_row["RMSLE_num"])
        raw_pipeline = ds_pipelines[best_model_name]

        try:
            check_is_fitted(raw_pipeline)
        except Exception as exc:
            print(
                f"[WARNING] Best pipeline '{best_model_name}' for {canonical_name} is not fitted "
                f"({exc}); skipping save."
            )
            continue

        contract_pipeline = ensure_target_scale_contract(
            raw_pipeline, loaded_data[spec["key"]]["train"], spec
        )

        # Smoke-verify prediction returns original-scale finite values
        feature_cols = spec["num_cols"] + spec["cat_cols"] + list(spec["ord_dict"].keys())
        sample_X = loaded_data[spec["key"]]["test"][feature_cols].iloc[:1]
        sample_pred = contract_pipeline.predict(sample_X)
        if not np.all(np.isfinite(sample_pred)):
            raise ValueError(
                f"Saved pipeline '{best_model_name}' for {canonical_name} produced non-finite prediction."
            )

        out_path = os.path.join(models_dir, spec["best_model_filename"])
        joblib.dump(contract_pipeline, out_path)
        metadata[spec["key"]] = {
            "dataset": canonical_name,
            "model_name": best_model_name,
            "filename": spec["best_model_filename"],
            "R2": float(best_row["R2"]),
            "RMSE": float(best_row["RMSE"]),
            "RMSLE": best_rmsle,
            "MAE": float(best_row["MAE"]),
            "MAPE (%)": float(best_row["MAPE (%)"]),
            "target_scale_contract": "TransformedTargetRegressor(log1p/expm1)",
        }
        print(
            f"[SAVED] Best model for {canonical_name}: '{best_model_name}' "
            f"(RMSLE={best_rmsle:.4f}) -> {out_path}"
        )

    if metadata:
        meta_path = os.path.join(models_dir, "best_models_metadata.json")
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, ensure_ascii=False)
        print(f"[SAVED] Best model metadata -> {meta_path}")


def try_generate_plots(summary_df: pd.DataFrame) -> None:
    """Safely invoke common/plots.py if available without blocking CSV export."""
    try:
        plots_mod = importlib.import_module("common.plots")
        plot_fn = getattr(plots_mod, "plot_model_comparison")
    except (ImportError, AttributeError) as exc:
        print(f"[INFO] Skipping plots (common.plots not ready: {exc}).")
        return

    figures_dir = os.path.join(ROOT_DIR, "results", "figures")
    os.makedirs(figures_dir, exist_ok=True)
    for metric, filename in [
        ("R2", "summary_comparison_r2.png"),
        ("RMSLE", "summary_comparison_rmsle.png"),
    ]:
        save_path = os.path.join(figures_dir, filename)
        try:
            plot_fn(summary_df, metric=metric, save_path=save_path)
        except (TypeError, ValueError, AttributeError) as exc:
            print(f"[WARNING] Failed to generate {filename}: {exc}")
            return
    print(f"[OK] Generated comparison plots in: {figures_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orchestrate Real Estate ML model training and evaluation."
    )
    parser.add_argument(
        "--only-available",
        action="store_true",
        help="Run only model modules that are currently importable and valid.",
    )
    parser.add_argument(
        "--save-best-models",
        action="store_true",
        help="Save best pipeline per dataset (lowest RMSLE) to models/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    available_modules, unavailable_modules = discover_model_modules()

    if unavailable_modules:
        print("\n[MODULE STATUS] Unavailable model modules:")
        for item in unavailable_modules:
            print(f"  - {item['module_path']} ({item['label']}): {item['reason']}")

        if not args.only_available:
            print(
                "\n[ERROR] Required model modules are missing. "
                "Re-run with --only-available to run only available modules."
            )
            return 1

    if not available_modules:
        print("[ERROR] No valid model modules found to execute.")
        return 1

    loaded_data = load_datasets()
    figures_dir = os.path.join(ROOT_DIR, "results", "figures")
    os.makedirs(figures_dir, exist_ok=True)
    all_frames: list[pd.DataFrame] = []
    pipelines_by_dataset: dict[str, dict[str, Any]] = {spec["key"]: {} for spec in DATASET_SPECS}

    for mod_spec in available_modules:
        module_path = mod_spec["module_path"]
        train_fn = mod_spec["train_fn"]
        print(f"\n[RUN] Executing module: {module_path}")

        for ds_spec in DATASET_SPECS:
            df_train = loaded_data[ds_spec["key"]]["train"]
            df_test = loaded_data[ds_spec["key"]]["test"]
            try:
                raw_output = invoke_training_function(
                    train_fn, df_train, df_test, ds_spec, figures_dir
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Training failed in module '{module_path}' on dataset "
                    f"'{ds_spec['name']}': {exc}"
                ) from exc

            res_df, trained_pipes = adapt_training_output(
                raw_output, module_path, ds_spec["name"]
            )
            normalized_df = normalize_results_schema(res_df, ds_spec["name"], module_path)
            all_frames.append(normalized_df)
            pipelines_by_dataset[ds_spec["key"]].update(trained_pipes)

    summary_df = pd.concat(all_frames, ignore_index=True)

    # Order columns consistently across all concatenated modules
    extra_cols = [col for col in summary_df.columns if col not in REQUIRED_COLUMNS]
    ordered_optional = [col for col in PREFERRED_OPTIONAL_COLUMNS if col in extra_cols]
    remaining_extra = [col for col in extra_cols if col not in ordered_optional]
    summary_df = summary_df[REQUIRED_COLUMNS + ordered_optional + remaining_extra]

    check_metric_validity(summary_df)

    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    summary_csv_path = os.path.join(results_dir, "summary_comparison.csv")
    summary_df.to_csv(summary_csv_path, index=False)

    print_metrics_table(summary_df, title="SUMMARY MODEL COMPARISON (ALL AVAILABLE MODULES)")
    print(f"[OK] Saved summary comparison to: {summary_csv_path}")

    try_generate_plots(summary_df)

    if args.save_best_models:
        save_best_models(summary_df, pipelines_by_dataset, loaded_data)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
