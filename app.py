"""Streamlit Web Application for Real Estate Price Prediction (King County & Indian Urban).

Implements:
- Market Switcher (King County USD vs Indian Urban INR Lakhs)
- Automatic best `.pkl` model loading with TransformedTargetRegressor contract (AUD-01)
  and lightweight Ridge fallback when `.pkl` is unavailable (AUD-10)
- Random Sample loader from Test set with full train+test boundary coverage (AUD-04)
- Pure `predict_single_house()` helper for independent unit testing
- Estimated log-space prediction interval (AUD-05) and interactive visualizations
"""

from __future__ import annotations

import glob
import json
import os
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from d1.config_d1 import CAT as CAT_D1, NUM as NUM_D1, ORD as ORD_D1, TARGET as TARGET_D1
from d2.config_d2 import CAT as CAT_D2, NUM as NUM_D2, ORD as ORD_D2, TARGET as TARGET_D2

MARKET_CONFIGS: dict[str, dict[str, Any]] = {
    "d1": {
        "label": "King County (Mỹ - USD)",
        "dataset_name": "King County (USD)",
        "canonical_test_name": "King County (USD) (Test)",
        "num_cols": NUM_D1,
        "cat_cols": CAT_D1,
        "ord_dict": ORD_D1,
        "target_col": TARGET_D1,
        "feature_cols": NUM_D1 + CAT_D1 + list(ORD_D1.keys()),
        "train_path": os.path.join(ROOT_DIR, "data", "processed", "d1_train.csv"),
        "test_path": os.path.join(ROOT_DIR, "data", "processed", "d1_test.csv"),
        "model_path": os.path.join(ROOT_DIR, "models", "d1_best_pipeline.pkl"),
        "ridge_alpha": 0.01833,
        "default_rmsle": 0.185,
        "unit": "USD",
    },
    "d2": {
        "label": "Indian Urban (Ấn Độ - INR Lakhs)",
        "dataset_name": "Indian Urban (Lakhs)",
        "canonical_test_name": "Indian Urban (Lakhs) (Test)",
        "num_cols": NUM_D2,
        "cat_cols": CAT_D2,
        "ord_dict": ORD_D2,
        "target_col": TARGET_D2,
        "feature_cols": NUM_D2 + CAT_D2 + list(ORD_D2.keys()),
        "train_path": os.path.join(ROOT_DIR, "data", "processed", "d2_train.csv"),
        "test_path": os.path.join(ROOT_DIR, "data", "processed", "d2_test.csv"),
        "clean_path": os.path.join(ROOT_DIR, "data", "processed", "d2_clean.csv"),
        "model_path": os.path.join(ROOT_DIR, "models", "d2_best_pipeline.pkl"),
        "ridge_alpha": 0.37927,
        "default_rmsle": 0.15,
        "unit": "INR Lakhs",
    },
}

METADATA_PATH = os.path.join(ROOT_DIR, "models", "best_models_metadata.json")
SUMMARY_CSV_PATH = os.path.join(ROOT_DIR, "results", "summary_comparison.csv")
BASELINE_CSV_PATH = os.path.join(ROOT_DIR, "results", "baseline_linear_results.csv")


def coerce_input_dataframe(
    input_dict_or_df: dict[str, Any] | pd.DataFrame,
    feature_cols: list[str],
    dtypes_map: dict[str, Any],
) -> pd.DataFrame:
    """Build a DataFrame with exact feature columns and coerced dtypes (e.g., zipcode -> int64)."""
    if isinstance(input_dict_or_df, pd.DataFrame):
        df = input_dict_or_df.copy()
    elif isinstance(input_dict_or_df, dict):
        df = pd.DataFrame([input_dict_or_df])
    else:
        raise TypeError(f"Expected dict or DataFrame, got {type(input_dict_or_df).__name__}")

    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    df = df[feature_cols].copy()
    for col in feature_cols:
        target_dtype = dtypes_map.get(col)
        if col == "zipcode":
            df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")
        elif target_dtype is not None:
            dtype_str = str(target_dtype)
            if "int" in dtype_str:
                df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")
            elif "float" in dtype_str:
                df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
            else:
                df[col] = df[col].astype(str)
    return df


def predict_single_house(
    model: Any,
    input_dict_or_df: dict[str, Any] | pd.DataFrame,
    feature_cols: list[str],
    dtypes_map: dict[str, Any],
) -> float:
    """Predict house price on the original scale without double expm1.

    Raises ValueError if the model is not wrapped in TransformedTargetRegressor
    or if input columns/types are invalid.
    """
    if not isinstance(model, TransformedTargetRegressor):
        raise ValueError(
            "Model must be wrapped in TransformedTargetRegressor(log1p/expm1) "
            "to guarantee original-scale predictions."
        )

    df_input = coerce_input_dataframe(input_dict_or_df, feature_cols, dtypes_map)
    if hasattr(model, "feature_names_in_"):
        df_input = df_input[list(model.feature_names_in_)]

    raw_pred = model.predict(df_input)
    pred_val = float(np.asarray(raw_pred, dtype=float).ravel()[0])
    if not np.isfinite(pred_val):
        raise ValueError(f"Model produced non-finite prediction: {pred_val}")
    return max(0.0, pred_val)


def compute_prediction_interval(y_pred: float, rmsle: float) -> tuple[float, float]:
    """Compute ~95% log-space prediction interval: exp(log1p(y_pred) +/- 1.96 * RMSLE) - 1."""
    safe_pred = max(0.0, float(y_pred))
    safe_rmsle = max(0.0, float(rmsle))
    log_pred = float(np.log1p(safe_pred))
    lower = max(0.0, float(np.expm1(log_pred - 1.96 * safe_rmsle)))
    upper = max(safe_pred, float(np.expm1(log_pred + 1.96 * safe_rmsle)))
    return lower, upper


def build_ridge_fallback(dataset_key: str) -> TransformedTargetRegressor:
    """Build and fit a lightweight Ridge fallback pipeline wrapped in TransformedTargetRegressor."""
    cfg = MARKET_CONFIGS[dataset_key]
    df_train = pd.read_csv(cfg["train_path"])

    transformers: list[tuple[str, Any, list[str]]] = [
        (
            "num",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
            cfg["num_cols"],
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            cfg["cat_cols"],
        ),
    ]
    if cfg["ord_dict"]:
        ord_cols = list(cfg["ord_dict"].keys())
        ord_cats = [cfg["ord_dict"][c] for c in ord_cols]
        transformers.append(
            (
                "ord",
                OrdinalEncoder(
                    categories=ord_cats,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ord_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", Ridge(alpha=cfg["ridge_alpha"])),
    ])
    model = TransformedTargetRegressor(
        regressor=pipe,
        func=np.log1p,
        inverse_func=np.expm1,
    )
    model.fit(df_train[cfg["feature_cols"]], df_train[cfg["target_col"]])
    return model


def _lookup_metrics_for_model(dataset_key: str, model_name: str | None = None) -> dict[str, Any]:
    """Look up R2, RMSLE, MAPE (%) from summary_comparison.csv or baseline_linear_results.csv."""
    cfg = MARKET_CONFIGS[dataset_key]
    for csv_path in (SUMMARY_CSV_PATH, BASELINE_CSV_PATH):
        if not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path)
        if "Dataset" not in df.columns:
            continue
        ds_df = df[df["Dataset"].astype(str).str.contains(cfg["dataset_name"], regex=False, na=False)]
        if ds_df.empty:
            continue
        if model_name and "Model" in ds_df.columns:
            matched = ds_df[ds_df["Model"] == model_name]
            if not matched.empty:
                row = matched.iloc[0]
                return {
                    "model_name": str(row["Model"]),
                    "R2": float(row["R2"]),
                    "RMSLE": float(row["RMSLE"]),
                    "MAPE (%)": float(row["MAPE (%)"]),
                }
        if "RMSLE" in ds_df.columns:
            row = ds_df.sort_values("RMSLE", ascending=True).iloc[0]
            return {
                "model_name": str(row.get("Model", "Best Model")),
                "R2": float(row["R2"]),
                "RMSLE": float(row["RMSLE"]),
                "MAPE (%)": float(row["MAPE (%)"]),
            }
    return {
        "model_name": model_name or "Ridge Fallback",
        "R2": None,
        "RMSLE": cfg["default_rmsle"],
        "MAPE (%)": None,
    }


@st.cache_resource
def load_model_and_metadata(dataset_key: str) -> dict[str, Any]:
    """Load best `.pkl` model if available, otherwise fall back to lightweight Ridge."""
    cfg = MARKET_CONFIGS[dataset_key]
    model_path = cfg["model_path"]

    if os.path.exists(model_path):
        model = joblib.load(model_path)
        if not isinstance(model, TransformedTargetRegressor):
            raise ValueError(
                f"Loaded model at {model_path} is not a TransformedTargetRegressor."
            )
        meta_entry: dict[str, Any] = {}
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, "r", encoding="utf-8") as fh:
                all_meta = json.load(fh)
            meta_entry = all_meta.get(dataset_key, {})

        model_name = meta_entry.get("model_name")
        metrics = _lookup_metrics_for_model(dataset_key, model_name=model_name)
        if meta_entry:
            metrics["model_name"] = meta_entry.get("model_name", metrics["model_name"])
            metrics["R2"] = meta_entry.get("R2", metrics["R2"])
            metrics["RMSLE"] = meta_entry.get("RMSLE", metrics["RMSLE"])
            metrics["MAPE (%)"] = meta_entry.get("MAPE (%)", metrics["MAPE (%)"])

        return {
            "model": model,
            "is_fallback": False,
            "model_name": metrics["model_name"],
            "metrics": metrics,
        }

    fallback_model = build_ridge_fallback(dataset_key)
    metrics = _lookup_metrics_for_model(dataset_key, model_name="Ridge Regression (L2)")
    return {
        "model": fallback_model,
        "is_fallback": True,
        "model_name": f"Ridge Fallback (alpha={cfg['ridge_alpha']})",
        "metrics": metrics,
    }


def compute_quartile_samples(df_test: pd.DataFrame, target_col: str) -> dict[str, dict[str, Any]]:
    """Find positional row indices in df_test nearest to Q1, median (Q2), and Q3 actual prices."""
    specs = [
        ("q1", "Bình dân (~Q1)", 0.25),
        ("q2", "Trung bình (~Q2)", 0.50),
        ("q3", "Cao cấp (~Q3)", 0.75),
    ]
    series = pd.to_numeric(df_test[target_col], errors="coerce")
    result: dict[str, dict[str, Any]] = {}
    for key, label, q in specs:
        q_val = float(series.quantile(q))
        pos = int((series - q_val).abs().to_numpy().argmin())
        actual = float(series.iloc[pos])
        result[key] = {
            "pos": pos,
            "quantile": q,
            "quantile_val": q_val,
            "actual": actual,
            "label": label,
        }
    return result


@st.cache_data
def load_market_data(dataset_key: str) -> dict[str, Any]:
    """Load train/test splits, column dtypes, bounds, categorical options, and quartile samples."""
    cfg = MARKET_CONFIGS[dataset_key]
    df_train = pd.read_csv(cfg["train_path"])
    df_test = pd.read_csv(cfg["test_path"])
    combined = pd.concat([df_train[cfg["feature_cols"]], df_test[cfg["feature_cols"]]], ignore_index=True)

    bounds: dict[str, tuple[float, float]] = {}
    for col in cfg["num_cols"]:
        bounds[col] = (float(combined[col].min()), float(combined[col].max()))

    cat_options: dict[str, list[Any]] = {}
    for col in cfg["cat_cols"]:
        if col == "zipcode":
            cat_options[col] = sorted(df_train[col].dropna().astype("int64").unique().tolist())
        else:
            cat_options[col] = sorted(combined[col].dropna().astype(str).unique().tolist())

    dtypes_map = {col: df_train[col].dtype for col in cfg["feature_cols"]}
    quartile_samples = compute_quartile_samples(df_test, cfg["target_col"])
    return {
        "df_test": df_test,
        "bounds": bounds,
        "cat_options": cat_options,
        "dtypes_map": dtypes_map,
        "quartile_samples": quartile_samples,
    }


@st.cache_data
def load_d2_clean() -> pd.DataFrame | None:
    """Load d2_clean.csv for Indian Urban price distribution chart."""
    clean_path = MARKET_CONFIGS["d2"]["clean_path"]
    if os.path.exists(clean_path):
        return pd.read_csv(clean_path)
    return None


@st.cache_data
def load_csv_if_exists(csv_path: str) -> pd.DataFrame | None:
    """Safely load a CSV file if present, returning None when missing or unreadable."""
    if not os.path.exists(csv_path):
        return None
    try:
        return pd.read_csv(csv_path)
    except Exception:
        return None


def _format_price(dataset_key: str, value: float) -> str:
    if dataset_key == "d1":
        return f"${value:,.0f}"
    return f"₹{value:,.2f} Lakhs"


def _format_price_delta(dataset_key: str, delta_val: float, pct_diff: float) -> str:
    sign = "-" if delta_val < 0 else "+"
    if dataset_key == "d1":
        return f"{sign}${abs(delta_val):,.0f} ({pct_diff:+.1f}%)"
    return f"{sign}₹{abs(delta_val):,.2f} Lakhs ({pct_diff:+.1f}%)"


def _inputs_match_sample(
    dataset_key: str,
    input_dict: dict[str, Any],
    sample_row: pd.Series,
) -> bool:
    """Check whether current widget values still match the loaded sample row."""
    cfg = MARKET_CONFIGS[dataset_key]
    for col in cfg["feature_cols"]:
        val = input_dict[col]
        ref = sample_row[col]
        if col in cfg["num_cols"]:
            if not np.isclose(float(val), float(ref), rtol=0.0, atol=1e-4):
                return False
        elif col == "zipcode":
            if int(val) != int(ref):
                return False
        else:
            if str(val) != str(ref):
                return False
    return True


def _build_prediction_interval_chart(
    dataset_key: str,
    lower: float,
    y_pred: float,
    upper: float,
    actual_val: float | None = None,
) -> go.Figure:
    """Build a compact horizontal Plotly chart for prediction interval & actual price marker."""
    fig = go.Figure()

    # Interval range bar
    fig.add_trace(
        go.Scatter(
            x=[lower, upper],
            y=[0, 0],
            mode="lines",
            line=dict(color="rgba(37, 99, 235, 0.35)", width=14),
            name="Khoảng ~95%",
            hoverinfo="skip",
        )
    )

    # Lower & Upper bound markers
    fig.add_trace(
        go.Scatter(
            x=[lower],
            y=[0],
            mode="markers+text",
            marker=dict(size=10, color="#64748B", symbol="line-ns-open", line=dict(width=3, color="#64748B")),
            text=[f"Cận dưới<br>{_format_price(dataset_key, lower)}"],
            textposition="bottom center",
            name="Cận dưới",
            hovertemplate=f"Cận dưới: {_format_price(dataset_key, lower)}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[upper],
            y=[0],
            mode="markers+text",
            marker=dict(size=10, color="#64748B", symbol="line-ns-open", line=dict(width=3, color="#64748B")),
            text=[f"Cận trên<br>{_format_price(dataset_key, upper)}"],
            textposition="bottom center",
            name="Cận trên",
            hovertemplate=f"Cận trên: {_format_price(dataset_key, upper)}<extra></extra>",
        )
    )

    # Predicted value marker
    fig.add_trace(
        go.Scatter(
            x=[y_pred],
            y=[0],
            mode="markers+text",
            marker=dict(size=14, color="#1D4ED8", symbol="diamond", line=dict(width=1.5, color="#FFFFFF")),
            text=[f"Dự đoán: {_format_price(dataset_key, y_pred)}"],
            textposition="top center",
            name="Dự đoán",
            hovertemplate=f"Giá dự đoán: {_format_price(dataset_key, y_pred)}<extra></extra>",
        )
    )

    # Actual sample value marker (when available)
    if actual_val is not None:
        fig.add_trace(
            go.Scatter(
                x=[actual_val],
                y=[0],
                mode="markers",
                marker=dict(size=14, color="#DC2626", symbol="star", line=dict(width=1, color="#FFFFFF")),
                name="Giá thực tế",
                hovertemplate=f"Giá thực tế (Mẫu Test): {_format_price(dataset_key, actual_val)}<extra></extra>",
            )
        )

    all_vals = [lower, y_pred, upper] + ([actual_val] if actual_val is not None else [])
    x_min = min(all_vals)
    x_max = max(all_vals)
    span = max(x_max - x_min, max(y_pred * 0.1, 1.0))

    xaxis_cfg: dict[str, Any] = dict(
        range=[max(0.0, x_min - 0.18 * span), x_max + 0.18 * span],
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.25)",
        zeroline=False,
    )
    if dataset_key == "d1":
        xaxis_cfg.update(tickprefix="$", tickformat=",.0f")
    else:
        xaxis_cfg.update(tickprefix="₹", ticksuffix=" Lakhs", tickformat=",.1f")

    fig.update_layout(
        height=215,
        margin=dict(l=14, r=14, t=18, b=42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=xaxis_cfg,
        yaxis=dict(visible=False, range=[-0.75, 0.75]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        showlegend=True,
    )
    return fig


def _render_result_panel(
    dataset_key: str,
    cfg: dict[str, Any],
    model_bundle: dict[str, Any],
    y_pred: float,
    lower: float,
    upper: float,
    using_sample: bool,
    sample_row: pd.Series,
    sample_idx: int,
    input_dict: dict[str, Any],
) -> None:
    """Render prediction hero card, interval bar, delta note, and contextual chart."""
    metrics = model_bundle["metrics"]
    rmsle_val = float(metrics["RMSLE"])
    mode_tag = "Fallback Baseline" if model_bundle["is_fallback"] else "Mô hình chính (.pkl)"
    formatted_pred = _format_price(dataset_key, y_pred)

    with st.container(border=True):
        st.caption(
            f"**{mode_tag}:** `{model_bundle['model_name']}` · "
            f"**RMSLE (Test):** `{rmsle_val:.4f}`"
        )
        st.markdown(
            f"""
            <div style="
                background: rgba(29, 78, 216, 0.08);
                border: 1px solid rgba(59, 130, 246, 0.35);
                border-radius: 10px;
                padding: 14px 18px;
                margin: 4px 0 12px 0;
            ">
                <div style="font-size: 0.85rem; opacity: 0.82; margin-bottom: 4px;">
                    Giá bất động sản dự đoán ({cfg['unit']})
                </div>
                <div style="font-size: 2.2rem; font-weight: 800; line-height: 1.15; letter-spacing: -0.02em;">
                    {formatted_pred}
                </div>
                <div style="font-size: 0.85rem; opacity: 0.82; margin-top: 6px;">
                    Khoảng ước lượng: <strong>{_format_price(dataset_key, lower)}</strong> – <strong>{_format_price(dataset_key, upper)}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        actual_val: float | None = None
        if using_sample and cfg["target_col"] in sample_row:
            actual_val = float(sample_row[cfg["target_col"]])
            delta_val = y_pred - actual_val
            pct_diff = (delta_val / actual_val * 100.0) if actual_val > 0 else 0.0
            delta_text = _format_price_delta(dataset_key, delta_val, pct_diff)
            inputs_edited = not _inputs_match_sample(dataset_key, input_dict, sample_row)

            mc1, mc2 = st.columns(2)
            with mc1:
                st.metric(
                    f"Giá thực tế (Mẫu Test #{sample_idx})",
                    _format_price(dataset_key, actual_val),
                    delta=delta_text,
                    delta_color="off",
                )
            with mc2:
                st.metric(
                    "Chênh lệch (Dự đoán − Thực tế)",
                    delta_text,
                )
            st.caption(
                "Chú thích `delta` = Dự đoán − Thực tế: dấu `+` nghĩa là mô hình dự đoán cao hơn giá thực tế; "
                "dấu `−` nghĩa là thấp hơn."
            )
            if inputs_edited:
                st.caption(
                    f"ℹ️ Thông số đầu vào đã được chỉnh tay khác với mẫu Test #{sample_idx} gốc."
                )

        fig_interval = _build_prediction_interval_chart(
            dataset_key=dataset_key,
            lower=lower,
            y_pred=y_pred,
            upper=upper,
            actual_val=actual_val,
        )
        st.plotly_chart(fig_interval, width="stretch")
        st.caption(
            "📏 Đây là **khoảng dự đoán ước lượng (~95% theo sai số log trên tập Test)**: "
            "`exp(ln(1 + ŷ) ± 1.96 × RMSLE) − 1`, không phải khoảng tin cậy kiểm chứng thống kê."
        )


def _render_comparison_tab(
    cfg: dict[str, Any],
    model_bundle: dict[str, Any],
) -> None:
    """Render Tab 2: Model comparison table from summary_comparison.csv + figures."""
    st.subheader("So sánh hiệu năng các mô hình trên tập Test")
    df_summary = load_csv_if_exists(SUMMARY_CSV_PATH)
    active_model_name = str(model_bundle["metrics"].get("model_name") or model_bundle["model_name"])
    active_dataset_name = cfg["canonical_test_name"]

    if df_summary is None or df_summary.empty:
        st.info(
            f"Chưa tìm thấy dữ liệu đối sánh tại `{SUMMARY_CSV_PATH}`. "
            "Hãy chạy `python main.py --save-best-models` để sinh bảng tổng hợp."
        )
    else:
        scope = st.radio(
            "Phạm vi hiển thị bảng đối sánh",
            options=["Thị trường đang chọn", "Tất cả thị trường"],
            horizontal=True,
            key="cmp_scope",
        )
        view_df = df_summary.copy()
        if scope == "Thị trường đang chọn" and "Dataset" in view_df.columns:
            filtered = view_df[view_df["Dataset"] == active_dataset_name]
            if not filtered.empty:
                view_df = filtered

        if "RMSLE" in view_df.columns:
            sort_cols = [c for c in ("Dataset", "RMSLE") if c in view_df.columns]
            view_df = view_df.sort_values(sort_cols, ascending=True).reset_index(drop=True)

        is_active = (
            (view_df["Dataset"].astype(str) == active_dataset_name)
            & (view_df["Model"].astype(str) == active_model_name)
            if {"Dataset", "Model"}.issubset(view_df.columns)
            else pd.Series(False, index=view_df.index)
        )
        view_df.insert(0, "Trạng thái", np.where(is_active, "⭐ Đang dùng", ""))

        preferred_cols = [
            "Trạng thái",
            "Dataset",
            "Model",
            "R2",
            "RMSE",
            "RMSLE",
            "MAE",
            "MAPE (%)",
            "Training Time (s)",
            "CV R2 (mean)",
            "CV RMSLE (mean)",
        ]
        display_cols = [c for c in preferred_cols if c in view_df.columns]
        table_df = view_df[display_cols].copy()

        def _highlight_active(row: pd.Series) -> list[str]:
            if row.get("Trạng thái") == "⭐ Đang dùng":
                return ["background-color: rgba(29, 78, 216, 0.16); font-weight: 600;"] * len(row)
            return [""] * len(row)

        st.caption(
            f"Mô hình đang kích hoạt cho **{cfg['label']}**: "
            f"`{model_bundle['model_name']}` (đối chiếu dòng highlight `⭐ Đang dùng`)."
        )
        col_cfg: dict[str, Any] = {
            "R2": st.column_config.NumberColumn("R²", format="%.4f"),
            "RMSE": st.column_config.NumberColumn("RMSE", format="%.2f"),
            "RMSLE": st.column_config.NumberColumn("RMSLE", format="%.4f"),
            "MAE": st.column_config.NumberColumn("MAE", format="%.2f"),
            "MAPE (%)": st.column_config.NumberColumn("MAPE (%)", format="%.2f%%"),
            "Training Time (s)": st.column_config.NumberColumn("Train (s)", format="%.2f"),
            "CV R2 (mean)": st.column_config.NumberColumn("CV R²", format="%.4f"),
            "CV RMSLE (mean)": st.column_config.NumberColumn("CV RMSLE", format="%.4f"),
        }
        try:
            styled_df = table_df.style.apply(_highlight_active, axis=1)
            st.dataframe(styled_df, width="stretch", hide_index=True, column_config=col_cfg)
        except Exception:
            st.dataframe(table_df, width="stretch", hide_index=True, column_config=col_cfg)

    st.markdown("---")
    st.subheader("Biểu đồ đối sánh trực quan")
    figures_dir = os.path.join(ROOT_DIR, "results", "figures")
    fig_paths = sorted(glob.glob(os.path.join(figures_dir, "summary_comparison_*.png")))
    if not fig_paths:
        st.info(
            "Chưa tìm thấy biểu đồ `results/figures/summary_comparison_*.png`. "
            "Hãy chạy `python main.py --save-best-models` để sinh biểu đồ."
        )
    else:
        cols = st.columns(min(2, len(fig_paths)))
        for idx, fig_path in enumerate(fig_paths):
            with cols[idx % len(cols)]:
                st.image(fig_path, caption=os.path.basename(fig_path), width="stretch")


def _render_single_market_errors(key: str) -> None:
    """Render segment error and top-5 error DataFrames for one market safely."""
    cfg = MARKET_CONFIGS[key]
    seg_path = os.path.join(ROOT_DIR, "results", f"{key}_segment_errors.csv")
    top5_path = os.path.join(ROOT_DIR, "results", f"{key}_top5_errors.csv")

    price_fmt = "$%,.0f" if key == "d1" else "₹%,.2f Lakhs"

    st.markdown(f"#### {cfg['label']}")
    st.caption("Sai số theo 4 phân khúc giá (Quartiles Q1–Q4)")
    seg_df = load_csv_if_exists(seg_path)
    if seg_df is None or seg_df.empty:
        st.info(
            f"Chưa tìm thấy `{seg_path}`. "
            "Hãy chạy `python scripts/error_analysis.py --model-source pkl` để tạo bảng phân khúc."
        )
    else:
        seg_col_cfg = {
            "count": st.column_config.NumberColumn("Số mẫu", format="%d"),
            "y_true_min": st.column_config.NumberColumn("Giá thấp nhất", format=price_fmt),
            "y_true_max": st.column_config.NumberColumn("Giá cao nhất", format=price_fmt),
            "MAE": st.column_config.NumberColumn("MAE", format=price_fmt),
            "RMSE": st.column_config.NumberColumn("RMSE", format=price_fmt),
            "MAPE (%)": st.column_config.NumberColumn("MAPE (%)", format="%.2f%%"),
            "RMSLE": st.column_config.NumberColumn("RMSLE", format="%.4f"),
        }
        st.dataframe(seg_df, width="stretch", hide_index=True, column_config=seg_col_cfg)

    st.caption("Top 5 mẫu dự đoán có sai số tuyệt đối (Abs_Error) lớn nhất trên tập Test")
    top5_df = load_csv_if_exists(top5_path)
    if top5_df is None or top5_df.empty:
        st.info(
            f"Chưa tìm thấy `{top5_path}`. "
            "Hãy chạy `python scripts/error_analysis.py --model-source pkl` để tạo bảng Top 5 sai số."
        )
    else:
        priority_cols = [
            "test_row_index",
            "y_true",
            "y_pred",
            "Residual",
            "Abs_Error",
            "Pct_Error (%)",
            "Log_Error",
        ]
        other_cols = [c for c in top5_df.columns if c not in priority_cols]
        ordered_cols = [c for c in priority_cols if c in top5_df.columns] + other_cols
        top5_col_cfg = {
            "test_row_index": st.column_config.NumberColumn("Test Index", format="%d"),
            "y_true": st.column_config.NumberColumn("Giá thực (y_true)", format=price_fmt),
            "y_pred": st.column_config.NumberColumn("Dự đoán (y_pred)", format=price_fmt),
            "Residual": st.column_config.NumberColumn("Residual", format=price_fmt),
            "Abs_Error": st.column_config.NumberColumn("Abs Error", format=price_fmt),
            "Pct_Error (%)": st.column_config.NumberColumn("Pct Error (%)", format="%.2f%%"),
            "Log_Error": st.column_config.NumberColumn("Log Error", format="%.4f"),
        }
        st.dataframe(
            top5_df[ordered_cols],
            width="stretch",
            hide_index=True,
            column_config=top5_col_cfg,
        )


def _render_error_analysis_tab(dataset_key: str) -> None:
    """Render Tab 3: Segment errors & Top 5 worst predictions for both markets."""
    st.subheader("Phân tích sai số mô hình trên tập Test")
    _render_single_market_errors(dataset_key)

    other_key = "d2" if dataset_key == "d1" else "d1"
    with st.expander(f"Xem thêm phân tích sai số — {MARKET_CONFIGS[other_key]['label']}", expanded=False):
        _render_single_market_errors(other_key)


def _get_default_row(df_test: pd.DataFrame, dataset_key: str) -> pd.Series:
    idx_key = f"sample_idx_{dataset_key}"
    if idx_key not in st.session_state:
        st.session_state[idx_key] = 0
    idx = int(st.session_state[idx_key]) % len(df_test)
    return df_test.iloc[idx]


def _format_binary_option(val: int) -> str:
    return "1 — Có" if int(val) == 1 else "0 — Không"


def _render_soft_logic_warnings(warnings_list: list[str]) -> None:
    """Render concise soft logic warnings without blocking predictions."""
    if not warnings_list:
        return
    st.warning("Lưu ý logic: " + " | ".join(warnings_list))
    st.caption("Cảnh báo mềm không chặn dự đoán; mô hình vẫn tính giá theo các giá trị đã nhập.")


def _sync_sample_to_state(
    dataset_key: str,
    row: pd.Series,
    cat_options: dict[str, list[Any]],
    force: bool = False,
) -> None:
    """Sync row values into Streamlit widget session_state keys cleanly."""
    if dataset_key == "d1":
        zip_opts = cat_options["zipcode"]
        row_zip = int(row["zipcode"])
        safe_zip = row_zip if row_zip in zip_opts else zip_opts[0]
        values: dict[str, Any] = {
            "d1_bedrooms": int(row["bedrooms"]),
            "d1_bathrooms": float(row["bathrooms"]),
            "d1_sqft_living": int(row["sqft_living"]),
            "d1_sqft_lot": int(row["sqft_lot"]),
            "d1_sqft_above": int(row["sqft_above"]),
            "d1_sqft_basement": int(row["sqft_basement"]),
            "d1_floors": float(row["floors"]),
            "d1_yr_built": int(row["yr_built"]),
            "d1_sale_year": int(row["sale_year"]),
            "d1_sale_month": int(row["sale_month"]),
            "d1_house_age": int(row["house_age"]),
            "d1_renovated": 1 if int(row["renovated"]) == 1 else 0,
            "d1_waterfront": 1 if int(row["waterfront"]) == 1 else 0,
            "d1_view": int(row["view"]),
            "d1_condition": int(row["condition"]),
            "d1_grade": int(row["grade"]),
            "d1_zipcode": safe_zip,
            "d1_lat": float(row["lat"]),
            "d1_long": float(row["long"]),
            "d1_sqft_living15": int(row["sqft_living15"]),
            "d1_sqft_lot15": int(row["sqft_lot15"]),
        }
    else:
        city_opts = cat_options["City"]
        prop_opts = cat_options["Property_Type"]
        loc_opts = ORD_D2["Locality_Type"]
        furn_opts = ORD_D2["Furnishing_Status"]
        row_city = str(row["City"])
        row_prop = str(row["Property_Type"])
        row_loc = str(row["Locality_Type"])
        row_furn = str(row["Furnishing_Status"])
        values = {
            "d2_bhk": int(row["BHK"]),
            "d2_bathrooms": int(row["Bathrooms"]),
            "d2_super_area": float(row["Super_Area_SqFt"]),
            "d2_carpet_area": float(row["Carpet_Area_SqFt"]),
            "d2_floor_num": int(row["Floor_Number"]),
            "d2_total_floors": int(row["Total_Floors"]),
            "d2_age": int(row["Age_of_Property"]),
            "d2_parking": 1 if int(row["Parking"]) == 1 else 0,
            "d2_lift": 1 if int(row["Lift_Available"]) == 1 else 0,
            "d2_gated": 1 if int(row["Gated_Community"]) == 1 else 0,
            "d2_dist_metro": float(row["Distance_to_Metro_km"]),
            "d2_dist_center": float(row["Distance_to_City_Center_km"]),
            "d2_city": row_city if row_city in city_opts else city_opts[0],
            "d2_prop_type": row_prop if row_prop in prop_opts else prop_opts[0],
            "d2_locality": row_loc if row_loc in loc_opts else loc_opts[0],
            "d2_furnishing": row_furn if row_furn in furn_opts else furn_opts[0],
        }

    for key, val in values.items():
        if force or key not in st.session_state:
            st.session_state[key] = val


def _apply_sample_index(
    dataset_key: str,
    sample_idx: int,
    df_test: pd.DataFrame,
    cat_options: dict[str, list[Any]],
    sample_tag: str,
) -> None:
    """Callback/helper to load a test-set row into session_state and input widgets."""
    safe_idx = int(sample_idx) % len(df_test)
    st.session_state[f"sample_idx_{dataset_key}"] = safe_idx
    st.session_state[f"using_sample_{dataset_key}"] = True
    st.session_state[f"sample_tag_{dataset_key}"] = sample_tag
    _sync_sample_to_state(dataset_key, df_test.iloc[safe_idx], cat_options, force=True)


def _render_d1_inputs(
    row: pd.Series,
    bounds: dict[str, tuple[float, float]],
    cat_options: dict[str, list[Any]],
) -> dict[str, Any]:
    """Render 21 grouped input widgets for King County (USD) with units and tooltips."""
    _sync_sample_to_state("d1", row, cat_options, force=False)
    tab_area, tab_qual, tab_loc = st.tabs([
        "📐 Diện tích & phòng",
        "⭐ Chất lượng & thời gian",
        "📍 Vị trí",
    ])

    with tab_area:
        c1, c2 = st.columns(2)
        with c1:
            bedrooms = st.number_input(
                "Phòng ngủ — bedrooms (phòng)",
                min_value=int(bounds["bedrooms"][0]),
                max_value=int(bounds["bedrooms"][1]),
                step=1,
                key="d1_bedrooms",
                help="Số phòng ngủ trong căn nhà (dải dữ liệu King County: 0–11 phòng).",
            )
            sqft_living = st.number_input(
                "DT sinh hoạt — sqft_living (sqft)",
                min_value=int(bounds["sqft_living"][0]),
                max_value=int(bounds["sqft_living"][1]),
                step=50,
                key="d1_sqft_living",
                help="Tổng diện tích sàn sinh hoạt trong nhà (foot vuông; 1 sqft ≈ 0.0929 m²). Thường bằng sqft_above + sqft_basement.",
            )
            sqft_above = st.number_input(
                "DT phần nổi — sqft_above (sqft)",
                min_value=int(bounds["sqft_above"][0]),
                max_value=int(bounds["sqft_above"][1]),
                step=50,
                key="d1_sqft_above",
                help="Diện tích sàn phần nổi trên mặt đất (foot vuông).",
            )
            floors = st.number_input(
                "Số tầng — floors (tầng)",
                min_value=float(bounds["floors"][0]),
                max_value=float(bounds["floors"][1]),
                step=0.5,
                key="d1_floors",
                help="Số tầng của căn nhà (1.0–3.5 tầng; bước 0.5 cho tầng lửng/áp mái).",
            )
        with c2:
            bathrooms = st.number_input(
                "Phòng tắm — bathrooms (phòng)",
                min_value=float(bounds["bathrooms"][0]),
                max_value=float(bounds["bathrooms"][1]),
                step=0.25,
                key="d1_bathrooms",
                help="Số phòng tắm theo chuẩn Mỹ (0.25 = bồn rửa/WC; 0.5 = half bath; 0.75 = có vòi sen; 1.0 = đầy đủ).",
            )
            sqft_lot = st.number_input(
                "DT đất — sqft_lot (sqft)",
                min_value=int(bounds["sqft_lot"][0]),
                max_value=int(bounds["sqft_lot"][1]),
                step=100,
                key="d1_sqft_lot",
                help="Tổng diện tích lô đất của bất động sản (foot vuông).",
            )
            sqft_basement = st.number_input(
                "DT tầng hầm — sqft_basement (sqft)",
                min_value=int(bounds["sqft_basement"][0]),
                max_value=int(bounds["sqft_basement"][1]),
                step=50,
                key="d1_sqft_basement",
                help="Diện tích sàn tầng hầm (foot vuông; bằng 0 nếu không có tầng hầm).",
            )

    with tab_qual:
        c1, c2 = st.columns(2)
        with c1:
            grade = st.slider(
                "Chất lượng xây dựng — grade (1–13)",
                min_value=int(bounds["grade"][0]),
                max_value=int(bounds["grade"][1]),
                key="d1_grade",
                help=(
                    "Thang đánh giá thiết kế & vật liệu xây dựng chuẩn King County (1–13): "
                    "1–3 rất sơ sài; 7 mức trung bình phổ thông; 8–10 tốt/khá cao cấp; 11–13 biệt thự hạng sang."
                ),
            )
            condition = st.slider(
                "Tình trạng bảo trì — condition (1–5)",
                min_value=int(bounds["condition"][0]),
                max_value=int(bounds["condition"][1]),
                key="d1_condition",
                help=(
                    "Mức độ bảo trì/hao mòn hiện tại của căn nhà (1–5): "
                    "1 xuống cấp nặng; 3 bảo trì bình thường; 5 rất tốt/như mới."
                ),
            )
            view = st.slider(
                "Mức độ tầm nhìn — view (0–4)",
                min_value=int(bounds["view"][0]),
                max_value=int(bounds["view"][1]),
                key="d1_view",
                help=(
                    "Chỉ số cảnh quan tầm nhìn (0–4): "
                    "0 không có view đặc biệt; 1–2 tầm nhìn khá; 3–4 tầm nhìn đẹp/rộng xuất sắc."
                ),
            )
            waterfront = st.selectbox(
                "Giáp mặt nước — waterfront (0/1)",
                options=[0, 1],
                format_func=_format_binary_option,
                key="d1_waterfront",
                help="Vị trí có mặt tiền giáp hồ, sông hoặc vịnh biển (0 = Không, 1 = Có).",
            )
            renovated = st.selectbox(
                "Đã cải tạo — renovated (0/1)",
                options=[0, 1],
                format_func=_format_binary_option,
                key="d1_renovated",
                help="Cờ cho biết nhà từng được cải tạo/nâng cấp (1 nếu yr_renovated > 0, ngược lại 0).",
            )
        with c2:
            yr_built = st.number_input(
                "Năm xây dựng — yr_built (năm)",
                min_value=int(bounds["yr_built"][0]),
                max_value=int(bounds["yr_built"][1]),
                step=1,
                key="d1_yr_built",
                help="Năm hoàn thành xây dựng ban đầu (1900–2015).",
            )
            sale_year = st.number_input(
                "Năm giao dịch — sale_year (năm)",
                min_value=int(bounds["sale_year"][0]),
                max_value=int(bounds["sale_year"][1]),
                step=1,
                key="d1_sale_year",
                help="Năm ghi nhận giao dịch bán nhà (2014 hoặc 2015).",
            )
            sale_month = st.number_input(
                "Tháng giao dịch — sale_month (1–12)",
                min_value=int(bounds["sale_month"][0]),
                max_value=int(bounds["sale_month"][1]),
                step=1,
                key="d1_sale_month",
                help="Tháng ghi nhận giao dịch (1–12).",
            )
            house_age = st.number_input(
                "Tuổi nhà khi bán — house_age (năm)",
                min_value=int(bounds["house_age"][0]),
                max_value=int(bounds["house_age"][1]),
                step=1,
                key="d1_house_age",
                help="Tuổi công trình tại thời điểm bán (= sale_year - yr_built; giá trị -1 là nhà bán trước khi hoàn thiện).",
            )

    with tab_loc:
        c1, c2 = st.columns(2)
        with c1:
            zip_opts = cat_options["zipcode"]
            zipcode = st.selectbox(
                "Mã bưu chính — zipcode (5 chữ số)",
                options=zip_opts,
                key="d1_zipcode",
                help="Mã vùng hành chính tại King County (kiểu int64 để khớp OneHotEncoder của mô hình).",
            )
            lat = st.number_input(
                "Vĩ độ — lat (°N)",
                min_value=float(bounds["lat"][0]),
                max_value=float(bounds["lat"][1]),
                step=0.001,
                format="%.4f",
                key="d1_lat",
                help="Tọa độ vĩ độ Bắc của căn nhà (47.16° – 47.78° N; khu vực phía Bắc gần Seattle/Bellevue thường đắt hơn).",
            )
            long_val = st.number_input(
                "Kinh độ — long (°W)",
                min_value=float(bounds["long"][0]),
                max_value=float(bounds["long"][1]),
                step=0.001,
                format="%.4f",
                key="d1_long",
                help="Tọa độ kinh độ Tây của căn nhà (-122.52° – -121.32° W).",
            )
        with c2:
            sqft_living15 = st.number_input(
                "DT sinh hoạt 15 nhà lân cận — sqft_living15 (sqft)",
                min_value=int(bounds["sqft_living15"][0]),
                max_value=int(bounds["sqft_living15"][1]),
                step=50,
                key="d1_sqft_living15",
                help="Diện tích sàn sinh hoạt trung bình của 15 căn nhà gần nhất (phản ánh mặt bằng khu phố).",
            )
            sqft_lot15 = st.number_input(
                "DT đất 15 nhà lân cận — sqft_lot15 (sqft)",
                min_value=int(bounds["sqft_lot15"][0]),
                max_value=int(bounds["sqft_lot15"][1]),
                step=100,
                key="d1_sqft_lot15",
                help="Diện tích lô đất trung bình của 15 căn nhà gần nhất (foot vuông).",
            )

    d1_warnings: list[str] = []
    if abs((sqft_above + sqft_basement) - sqft_living) > 1e-6:
        d1_warnings.append(
            f"`sqft_above` ({sqft_above:,}) + `sqft_basement` ({sqft_basement:,}) "
            f"= {sqft_above + sqft_basement:,} ≠ `sqft_living` ({sqft_living:,} sqft)"
        )
    _render_soft_logic_warnings(d1_warnings)

    return {
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "sqft_above": sqft_above,
        "sqft_basement": sqft_basement,
        "yr_built": yr_built,
        "lat": lat,
        "long": long_val,
        "sqft_living15": sqft_living15,
        "sqft_lot15": sqft_lot15,
        "sale_year": sale_year,
        "sale_month": sale_month,
        "house_age": house_age,
        "renovated": renovated,
        "waterfront": waterfront,
        "view": view,
        "condition": condition,
        "grade": grade,
        "zipcode": int(zipcode),
    }


def _render_d2_inputs(
    row: pd.Series,
    bounds: dict[str, tuple[float, float]],
    cat_options: dict[str, list[Any]],
) -> dict[str, Any]:
    """Render 16 grouped input widgets for Indian Urban (INR Lakhs) with units and tooltips."""
    _sync_sample_to_state("d2", row, cat_options, force=False)
    tab_space, tab_util, tab_cat = st.tabs([
        "🏠 Không gian",
        "🛎️ Tiện ích",
        "🏷️ Phân loại",
    ])

    with tab_space:
        c1, c2 = st.columns(2)
        with c1:
            bhk = st.number_input(
                "Số phòng — BHK (phòng)",
                min_value=int(bounds["BHK"][0]),
                max_value=int(bounds["BHK"][1]),
                step=1,
                key="d2_bhk",
                help="Chuẩn Bedroom-Hall-Kitchen tại Ấn Độ (số phòng ngủ + phòng khách + bếp; dải 1–6).",
            )
            super_area = st.number_input(
                "DT xây dựng gộp — Super_Area_SqFt (sqft)",
                min_value=float(bounds["Super_Area_SqFt"][0]),
                max_value=float(bounds["Super_Area_SqFt"][1]),
                step=25.0,
                key="d2_super_area",
                help="Tổng diện tích xây dựng bao gồm tường và phần sở hữu chung (foot vuông; tập sạch ≥ 100 sqft).",
            )
            floor_num = st.number_input(
                "Tầng căn hộ — Floor_Number (tầng)",
                min_value=int(bounds["Floor_Number"][0]),
                max_value=int(bounds["Floor_Number"][1]),
                step=1,
                key="d2_floor_num",
                help="Vị trí tầng của căn hộ (0 = tầng trệt; hợp lệ khi ≤ Total_Floors).",
            )
            age_prop = st.number_input(
                "Tuổi công trình — Age_of_Property (năm)",
                min_value=int(bounds["Age_of_Property"][0]),
                max_value=int(bounds["Age_of_Property"][1]),
                step=1,
                key="d2_age",
                help="Số năm tuổi công trình tính tới thời điểm khảo sát (0 = mới xây; tối đa 39 năm).",
            )
        with c2:
            bathrooms = st.number_input(
                "Phòng tắm — Bathrooms (phòng)",
                min_value=int(bounds["Bathrooms"][0]),
                max_value=int(bounds["Bathrooms"][1]),
                step=1,
                key="d2_bathrooms",
                help="Tổng số phòng tắm (dải 1–6 phòng).",
            )
            carpet_area = st.number_input(
                "DT sử dụng lọt lòng — Carpet_Area_SqFt (sqft)",
                min_value=float(bounds["Carpet_Area_SqFt"][0]),
                max_value=float(bounds["Carpet_Area_SqFt"][1]),
                step=25.0,
                key="d2_carpet_area",
                help="Diện tích sử dụng thực tế bên trong căn nhà (foot vuông; hợp lệ khi ≤ Super_Area_SqFt).",
            )
            total_floors = st.number_input(
                "Tổng số tầng — Total_Floors (tầng)",
                min_value=int(bounds["Total_Floors"][0]),
                max_value=int(bounds["Total_Floors"][1]),
                step=1,
                key="d2_total_floors",
                help="Tổng số tầng của tòa nhà/công trình (1–44 tầng).",
            )

    with tab_util:
        c1, c2 = st.columns(2)
        with c1:
            parking = st.selectbox(
                "Chỗ đỗ xe — Parking (0/1)",
                options=[0, 1],
                format_func=_format_binary_option,
                key="d2_parking",
                help="Bất động sản có chỗ đỗ xe riêng/nội khu hay không (0 = Không, 1 = Có).",
            )
            lift = st.selectbox(
                "Thang máy — Lift_Available (0/1)",
                options=[0, 1],
                format_func=_format_binary_option,
                key="d2_lift",
                help="Tòa nhà có thang máy hay không (0 = Không, 1 = Có).",
            )
            gated = st.selectbox(
                "Khu khép kín — Gated_Community (0/1)",
                options=[0, 1],
                format_func=_format_binary_option,
                key="d2_gated",
                help="Thuộc khu dân cư khép kín có bảo vệ/kiểm soát ra vào (0 = Không, 1 = Có).",
            )
        with c2:
            dist_metro = st.number_input(
                "Cách ga Metro — Distance_to_Metro_km (km)",
                min_value=float(bounds["Distance_to_Metro_km"][0]),
                max_value=float(bounds["Distance_to_Metro_km"][1]),
                step=0.5,
                key="d2_dist_metro",
                help="Khoảng cách từ căn nhà đến ga tàu điện ngầm gần nhất (đơn vị: km).",
            )
            dist_center = st.number_input(
                "Cách trung tâm — Distance_to_City_Center_km (km)",
                min_value=float(bounds["Distance_to_City_Center_km"][0]),
                max_value=float(bounds["Distance_to_City_Center_km"][1]),
                step=0.5,
                key="d2_dist_center",
                help="Khoảng cách đến khu vực trung tâm thành phố (đơn vị: km).",
            )

    with tab_cat:
        c1, c2 = st.columns(2)
        with c1:
            city_opts = cat_options["City"]
            city = st.selectbox(
                "Thành phố — City (đô thị)",
                options=city_opts,
                key="d2_city",
                help="10 đại đô thị tại Ấn Độ (ví dụ Mumbai và Delhi có mặt bằng giá cao hơn rõ rệt).",
            )
            prop_opts = cat_options["Property_Type"]
            prop_type = st.selectbox(
                "Loại hình — Property_Type (loại nhà)",
                options=prop_opts,
                key="d2_prop_type",
                help="Loại hình bất động sản: Apartment, Builder Floor, Independent House hoặc Villa.",
            )
        with c2:
            loc_opts = ORD_D2["Locality_Type"]
            locality = st.selectbox(
                "Phân khúc vị trí — Locality_Type (thứ bậc)",
                options=loc_opts,
                key="d2_locality",
                help="Thứ bậc khu vực tăng dần theo giá trị: Affordable < Mid-Range < Premium.",
            )
            furn_opts = ORD_D2["Furnishing_Status"]
            furnishing = st.selectbox(
                "Nội thất — Furnishing_Status (thứ bậc)",
                options=furn_opts,
                key="d2_furnishing",
                help="Mức độ hoàn thiện nội thất tăng dần: Unfurnished < Semi-Furnished < Furnished.",
            )

    warnings_list: list[str] = []
    if carpet_area > super_area:
        warnings_list.append(
            f"`Carpet_Area_SqFt` ({carpet_area:,.0f} sqft) > `Super_Area_SqFt` ({super_area:,.0f} sqft)"
        )
    if floor_num > total_floors:
        warnings_list.append(
            f"`Floor_Number` ({floor_num}) > `Total_Floors` ({total_floors})"
        )
    _render_soft_logic_warnings(warnings_list)

    return {
        "BHK": bhk,
        "Bathrooms": bathrooms,
        "Super_Area_SqFt": super_area,
        "Carpet_Area_SqFt": carpet_area,
        "Floor_Number": floor_num,
        "Total_Floors": total_floors,
        "Age_of_Property": age_prop,
        "Parking": parking,
        "Lift_Available": lift,
        "Gated_Community": gated,
        "Distance_to_Metro_km": dist_metro,
        "Distance_to_City_Center_km": dist_center,
        "City": city,
        "Property_Type": prop_type,
        "Locality_Type": locality,
        "Furnishing_Status": furnishing,
    }


def run_app() -> None:
    """Main Streamlit UI entry point."""
    st.set_page_config(
        page_title="Dự đoán Giá Bất Động Sản | PTIT ML",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🏠 Hệ thống Dự đoán Giá Bất Động Sản")
    st.caption("So sánh hai thị trường: King County (Mỹ - USD) & Indian Urban (Ấn Độ - INR Lakhs)")

    # Sidebar: Market Switcher & Model Status
    market_options = list(MARKET_CONFIGS.keys())
    dataset_key = st.sidebar.radio(
        "Chọn thị trường bất động sản",
        options=market_options,
        format_func=lambda k: MARKET_CONFIGS[k]["label"],
        key="market_switcher",
    )
    cfg = MARKET_CONFIGS[dataset_key]

    model_bundle = load_model_and_metadata(dataset_key)
    market_data = load_market_data(dataset_key)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Trạng thái mô hình")
    if model_bundle["is_fallback"]:
        st.sidebar.warning(f"[Chế độ Fallback - Baseline]\n{model_bundle['model_name']}")
    else:
        st.sidebar.success(f"Đã nạp: **{model_bundle['model_name']}**")

    metrics = model_bundle["metrics"]
    if metrics.get("R2") is not None:
        st.sidebar.metric("R² (Test)", f"{metrics['R2']:.4f}")
    st.sidebar.metric("RMSLE (Test)", f"{metrics['RMSLE']:.4f}")
    if metrics.get("MAPE (%)") is not None:
        st.sidebar.metric("MAPE (%)", f"{metrics['MAPE (%)']:.2f}%")

    if model_bundle["is_fallback"]:
        st.warning(
            f"⚠️ **Chế độ Fallback (Baseline):** Chưa tìm thấy checkpoint `{os.path.basename(cfg['model_path'])}`, "
            f"ứng dụng đang chạy dự phòng bằng `{model_bundle['model_name']}`. "
            "Chạy `python main.py --save-best-models` để nạp mô hình chính (.pkl)."
        )

    # Main navigation tabs
    tab_predict, tab_compare, tab_errors = st.tabs([
        "Dự đoán",
        "So sánh mô hình",
        "Phân tích sai số",
    ])

    df_test = market_data["df_test"]
    with tab_predict:
        left_col, right_col = st.columns([3, 2], gap="large")

        with left_col:
            st.subheader(f"Thông số căn nhà — {cfg['label']}")
            q_samples = market_data["quartile_samples"]
            b_rand, b_q1, b_q2, b_q3 = st.columns(4)
            with b_rand:
                st.button(
                    "🎲 Random Sample",
                    key=f"btn_random_{dataset_key}",
                    width="stretch",
                    help="Tải ngẫu nhiên một căn nhà từ tập Test.",
                    on_click=_apply_sample_index,
                    args=(
                        dataset_key,
                        int(np.random.randint(0, len(df_test))),
                        df_test,
                        market_data["cat_options"],
                        "Ngẫu nhiên (Test)",
                    ),
                )
            with b_q1:
                q1_info = q_samples["q1"]
                st.button(
                    "🏡 Bình dân (Q1)",
                    key=f"btn_q1_{dataset_key}",
                    width="stretch",
                    help=(
                        f"Mẫu Test #{q1_info['pos']} gần phân vị Q1 "
                        f"({_format_price(dataset_key, q1_info['actual'])})."
                    ),
                    on_click=_apply_sample_index,
                    args=(
                        dataset_key,
                        q1_info["pos"],
                        df_test,
                        market_data["cat_options"],
                        q1_info["label"],
                    ),
                )
            with b_q2:
                q2_info = q_samples["q2"]
                st.button(
                    "🏘️ Trung bình (Q2)",
                    key=f"btn_q2_{dataset_key}",
                    width="stretch",
                    help=(
                        f"Mẫu Test #{q2_info['pos']} gần trung vị "
                        f"({_format_price(dataset_key, q2_info['actual'])})."
                    ),
                    on_click=_apply_sample_index,
                    args=(
                        dataset_key,
                        q2_info["pos"],
                        df_test,
                        market_data["cat_options"],
                        q2_info["label"],
                    ),
                )
            with b_q3:
                q3_info = q_samples["q3"]
                st.button(
                    "🏰 Cao cấp (Q3)",
                    key=f"btn_q3_{dataset_key}",
                    width="stretch",
                    help=(
                        f"Mẫu Test #{q3_info['pos']} gần phân vị Q3 "
                        f"({_format_price(dataset_key, q3_info['actual'])})."
                    ),
                    on_click=_apply_sample_index,
                    args=(
                        dataset_key,
                        q3_info["pos"],
                        df_test,
                        market_data["cat_options"],
                        q3_info["label"],
                    ),
                )

            sample_row = _get_default_row(df_test, dataset_key)
            using_sample = st.session_state.get(f"using_sample_{dataset_key}", True)
            current_idx = int(st.session_state.get(f"sample_idx_{dataset_key}", 0)) % len(df_test)
            current_tag = st.session_state.get(f"sample_tag_{dataset_key}", "Mặc định (Test #0)")
            st.caption(
                f"Mẫu nguồn: **#{current_idx}** ({current_tag}) · "
                f"Giá thực: **{_format_price(dataset_key, float(sample_row[cfg['target_col']]))}**"
            )

            if dataset_key == "d1":
                input_dict = _render_d1_inputs(sample_row, market_data["bounds"], market_data["cat_options"])
            else:
                input_dict = _render_d2_inputs(sample_row, market_data["bounds"], market_data["cat_options"])

        # Predict on current inputs with visual spinner
        with st.spinner("Đang tính toán dự đoán giá bất động sản..."):
            y_pred = predict_single_house(
                model_bundle["model"],
                input_dict,
                cfg["feature_cols"],
                market_data["dtypes_map"],
            )
            lower, upper = compute_prediction_interval(y_pred, metrics["RMSLE"])

        with right_col:
            st.subheader("Kết quả dự đoán")
            sample_idx = int(st.session_state.get(f"sample_idx_{dataset_key}", 0)) % len(df_test)
            _render_result_panel(
                dataset_key=dataset_key,
                cfg=cfg,
                model_bundle=model_bundle,
                y_pred=y_pred,
                lower=lower,
                upper=upper,
                using_sample=using_sample,
                sample_row=sample_row,
                sample_idx=sample_idx,
                input_dict=input_dict,
            )

            st.markdown("#### Trực quan hóa vị trí / phân khúc")
            if dataset_key == "d1":
                map_df = pd.DataFrame({"lat": [float(input_dict["lat"])], "lon": [float(input_dict["long"])]})
                try:
                    fig_map = px.scatter_map(
                        map_df,
                        lat="lat",
                        lon="lon",
                        zoom=10,
                        height=320,
                        title=f"Vị trí tại King County (Zipcode {input_dict['zipcode']})",
                    )
                    fig_map.update_traces(marker=dict(size=14, color="#DC2626"))
                    st.plotly_chart(fig_map, width="stretch")
                except Exception:
                    st.map(map_df)
            else:
                d2_clean = load_d2_clean()
                if d2_clean is not None:
                    subset = d2_clean[
                        (d2_clean["City"] == input_dict["City"])
                        & (d2_clean["Property_Type"] == input_dict["Property_Type"])
                    ]
                    if not subset.empty:
                        fig_hist = px.histogram(
                            subset,
                            x="Price_INR_Lakhs",
                            nbins=40,
                            height=320,
                            title=f"Phân phối giá {input_dict['Property_Type']} tại {input_dict['City']}",
                            labels={"Price_INR_Lakhs": "Giá (INR Lakhs)"},
                        )
                        fig_hist.add_vline(
                            x=y_pred,
                            line_dash="dash",
                            line_color="#DC2626",
                            annotation_text=f"Dự đoán: {_format_price('d2', y_pred)}",
                        )
                        st.plotly_chart(fig_hist, width="stretch")
                    else:
                        st.info("Không có dữ liệu phân khúc tương ứng trong d2_clean.csv.")

    with tab_compare:
        _render_comparison_tab(cfg, model_bundle)

    with tab_errors:
        _render_error_analysis_tab(dataset_key)


if __name__ == "__main__":
    run_app()
