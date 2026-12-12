"""Error analysis script for King County (D1) and Indian Urban (D2) test sets.

Computes per-sample residuals, absolute/percentage/log errors, exports Top 5
highest-Abs_Error samples (`results/d1_top5_errors.csv`, `results/d2_top5_errors.csv`),
prints Top 5 by `Pct_Error (%)`, and summarizes metrics across 4 price quartiles.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app import MARKET_CONFIGS, build_ridge_fallback, coerce_input_dataframe
from common.metrics import calculate_metrics

ERROR_COLUMNS = [
    "test_row_index",
    "y_true",
    "y_pred",
    "Residual",
    "Abs_Error",
    "Pct_Error (%)",
    "Log_Error",
]
SEGMENT_LABELS = ["Thấp (Q1)", "Trung bình (Q2)", "Cao (Q3)", "Siêu sang (Q4)"]


def load_model_for_analysis(dataset_key: str, model_source: str) -> tuple[TransformedTargetRegressor, str]:
    """Load model according to `--model-source` ('auto' | 'pkl' | 'ridge-fallback')."""
    cfg = MARKET_CONFIGS[dataset_key]
    model_path = cfg["model_path"]

    if model_source == "ridge-fallback":
        return build_ridge_fallback(dataset_key), f"Ridge Fallback (alpha={cfg['ridge_alpha']})"

    if model_source == "pkl":
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Missing required model file: {model_path}")
        model = joblib.load(model_path)
        if not isinstance(model, TransformedTargetRegressor):
            raise ValueError(
                f"Model at {model_path} must be wrapped in TransformedTargetRegressor."
            )
        return model, f"PKL ({os.path.basename(model_path)})"

    if model_source == "auto":
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            if not isinstance(model, TransformedTargetRegressor):
                raise ValueError(
                    f"Model at {model_path} must be wrapped in TransformedTargetRegressor."
                )
            return model, f"PKL ({os.path.basename(model_path)})"
        return build_ridge_fallback(dataset_key), f"Ridge Fallback (alpha={cfg['ridge_alpha']})"

    raise ValueError(f"Unsupported model_source: {model_source}")


def compute_sample_errors(
    model: TransformedTargetRegressor,
    df_test: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
) -> pd.DataFrame:
    """Predict on df_test features (without TARGET) and compute per-sample error columns."""
    if not isinstance(model, TransformedTargetRegressor):
        raise ValueError(
            "Model must be wrapped in TransformedTargetRegressor(log1p/expm1)."
        )

    dtypes_map = {col: df_test[col].dtype for col in feature_cols}
    X_test = coerce_input_dataframe(df_test, feature_cols, dtypes_map)
    if hasattr(model, "feature_names_in_"):
        X_test = X_test[list(model.feature_names_in_)]

    y_true = df_test[target_col].to_numpy(dtype=float)
    y_pred = np.asarray(model.predict(X_test), dtype=float)
    y_pred_clipped = np.clip(y_pred, 0.0, None)

    residual = y_true - y_pred
    abs_error = np.abs(residual)
    pct_error = np.where(y_true != 0.0, abs_error / np.abs(y_true) * 100.0, np.nan)
    log_error = np.abs(np.log1p(np.clip(y_true, 0.0, None)) - np.log1p(y_pred_clipped))

    out_df = df_test[feature_cols].copy().reset_index(drop=True)
    out_df["test_row_index"] = np.arange(len(out_df), dtype=int)
    out_df["y_true"] = y_true
    out_df["y_pred"] = y_pred
    out_df["Residual"] = residual
    out_df["Abs_Error"] = abs_error
    out_df["Pct_Error (%)"] = pct_error
    out_df["Log_Error"] = log_error
    return out_df


def compute_price_segment_summary(error_df: pd.DataFrame) -> pd.DataFrame:
    """Compute count, MAE, RMSE, MAPE (%), RMSLE across 4 price quartiles."""
    seg_series = pd.qcut(error_df["y_true"], q=4, labels=SEGMENT_LABELS, duplicates="drop")
    rows: list[dict[str, Any]] = []
    for label in seg_series.cat.categories:
        mask = seg_series == label
        sub = error_df[mask]
        metrics = calculate_metrics(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy())
        rows.append(
            {
                "Segment": str(label),
                "count": int(len(sub)),
                "y_true_min": float(sub["y_true"].min()),
                "y_true_max": float(sub["y_true"].max()),
                "MAE": float(metrics["MAE"]),
                "RMSE": float(metrics["RMSE"]),
                "MAPE (%)": float(metrics["MAPE (%)"]),
                "RMSLE": float(metrics["RMSLE"]),
            }
        )
    return pd.DataFrame(rows)


def run_error_analysis(
    model_source: str = "auto",
    output_dir: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Run error analysis for D1 and D2, save CSVs, and print summary tables."""
    results_dir = output_dir or os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    outputs: dict[str, dict[str, Any]] = {}

    for dataset_key in ("d1", "d2"):
        cfg = MARKET_CONFIGS[dataset_key]
        df_test = pd.read_csv(cfg["test_path"])
        model, source_label = load_model_for_analysis(dataset_key, model_source)

        error_df = compute_sample_errors(
            model=model,
            df_test=df_test,
            feature_cols=cfg["feature_cols"],
            target_col=cfg["target_col"],
        )

        top5_abs = (
            error_df.sort_values("Abs_Error", ascending=False)
            .head(5)
            .reset_index(drop=True)
        )
        top5_pct = (
            error_df.sort_values("Pct_Error (%)", ascending=False)
            .head(5)
            .reset_index(drop=True)
        )
        segment_df = compute_price_segment_summary(error_df)

        top5_path = os.path.join(results_dir, f"{dataset_key}_top5_errors.csv")
        seg_path = os.path.join(results_dir, f"{dataset_key}_segment_errors.csv")
        top5_abs.to_csv(top5_path, index=False)
        segment_df.to_csv(seg_path, index=False)

        print(f"\n{'=' * 80}")
        print(f"ERROR ANALYSIS — {cfg['dataset_name']} | Model: {source_label}")
        print(f"Saved Top 5 Abs_Error -> {top5_path}")
        print("\n[Top 5 Abs_Error]")
        print(
            top5_abs[
                ["test_row_index", "y_true", "y_pred", "Residual", "Abs_Error", "Pct_Error (%)", "Log_Error"]
            ].to_string(index=False)
        )
        print("\n[Top 5 Pct_Error (%)]")
        print(
            top5_pct[
                ["test_row_index", "y_true", "y_pred", "Residual", "Abs_Error", "Pct_Error (%)", "Log_Error"]
            ].to_string(index=False)
        )
        print("\n[4 Price Segments]")
        print(segment_df.to_string(index=False))

        outputs[dataset_key] = {
            "source_label": source_label,
            "top5_abs": top5_abs,
            "top5_pct": top5_pct,
            "segment_df": segment_df,
            "top5_path": top5_path,
            "seg_path": seg_path,
        }

    return outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run error analysis on D1 and D2 test sets.")
    parser.add_argument(
        "--model-source",
        choices=["auto", "pkl", "ridge-fallback"],
        default="auto",
        help="Model source to evaluate: auto (prefer .pkl), pkl (strict), or ridge-fallback.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_error_analysis(model_source=args.model_source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
