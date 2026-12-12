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

import json
import os
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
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


@st.cache_data
def load_market_data(dataset_key: str) -> dict[str, Any]:
    """Load train/test splits, column dtypes, bounds, and categorical options."""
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
    return {
        "df_test": df_test,
        "bounds": bounds,
        "cat_options": cat_options,
        "dtypes_map": dtypes_map,
    }


@st.cache_data
def load_d2_clean() -> pd.DataFrame | None:
    """Load d2_clean.csv for Indian Urban price distribution chart."""
    clean_path = MARKET_CONFIGS["d2"]["clean_path"]
    if os.path.exists(clean_path):
        return pd.read_csv(clean_path)
    return None


def _format_price(dataset_key: str, value: float) -> str:
    if dataset_key == "d1":
        return f"${value:,.0f}"
    return f"₹{value:,.2f} Lakhs"


def _get_default_row(df_test: pd.DataFrame, dataset_key: str) -> pd.Series:
    idx_key = f"sample_idx_{dataset_key}"
    if idx_key not in st.session_state:
        st.session_state[idx_key] = 0
    idx = int(st.session_state[idx_key]) % len(df_test)
    return df_test.iloc[idx]


def _render_d1_inputs(
    row: pd.Series,
    bounds: dict[str, tuple[float, float]],
    cat_options: dict[str, list[Any]],
) -> dict[str, Any]:
    """Render 21 input widgets for King County (USD)."""
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Diện tích & Phòng**")
        bedrooms = st.number_input(
            "bedrooms",
            min_value=int(bounds["bedrooms"][0]),
            max_value=int(bounds["bedrooms"][1]),
            value=int(row["bedrooms"]),
            step=1,
            key="d1_bedrooms",
        )
        bathrooms = st.number_input(
            "bathrooms",
            min_value=float(bounds["bathrooms"][0]),
            max_value=float(bounds["bathrooms"][1]),
            value=float(row["bathrooms"]),
            step=0.25,
            key="d1_bathrooms",
        )
        sqft_living = st.number_input(
            "sqft_living",
            min_value=int(bounds["sqft_living"][0]),
            max_value=int(bounds["sqft_living"][1]),
            value=int(row["sqft_living"]),
            step=50,
            key="d1_sqft_living",
        )
        sqft_lot = st.number_input(
            "sqft_lot",
            min_value=int(bounds["sqft_lot"][0]),
            max_value=int(bounds["sqft_lot"][1]),
            value=int(row["sqft_lot"]),
            step=100,
            key="d1_sqft_lot",
        )
        sqft_above = st.number_input(
            "sqft_above",
            min_value=int(bounds["sqft_above"][0]),
            max_value=int(bounds["sqft_above"][1]),
            value=int(row["sqft_above"]),
            step=50,
            key="d1_sqft_above",
        )
        sqft_basement = st.number_input(
            "sqft_basement",
            min_value=int(bounds["sqft_basement"][0]),
            max_value=int(bounds["sqft_basement"][1]),
            value=int(row["sqft_basement"]),
            step=50,
            key="d1_sqft_basement",
        )
        floors = st.number_input(
            "floors",
            min_value=float(bounds["floors"][0]),
            max_value=float(bounds["floors"][1]),
            value=float(row["floors"]),
            step=0.5,
            key="d1_floors",
        )

    with col2:
        st.markdown("**Thời gian & Chất lượng**")
        yr_built = st.number_input(
            "yr_built",
            min_value=int(bounds["yr_built"][0]),
            max_value=int(bounds["yr_built"][1]),
            value=int(row["yr_built"]),
            step=1,
            key="d1_yr_built",
        )
        sale_year = st.number_input(
            "sale_year",
            min_value=int(bounds["sale_year"][0]),
            max_value=int(bounds["sale_year"][1]),
            value=int(row["sale_year"]),
            step=1,
            key="d1_sale_year",
        )
        sale_month = st.number_input(
            "sale_month",
            min_value=int(bounds["sale_month"][0]),
            max_value=int(bounds["sale_month"][1]),
            value=int(row["sale_month"]),
            step=1,
            key="d1_sale_month",
        )
        house_age = st.number_input(
            "house_age",
            min_value=int(bounds["house_age"][0]),
            max_value=int(bounds["house_age"][1]),
            value=int(row["house_age"]),
            step=1,
            key="d1_house_age",
        )
        renovated = st.selectbox(
            "renovated",
            options=[0, 1],
            index=1 if int(row["renovated"]) == 1 else 0,
            key="d1_renovated",
        )
        waterfront = st.selectbox(
            "waterfront",
            options=[0, 1],
            index=1 if int(row["waterfront"]) == 1 else 0,
            key="d1_waterfront",
        )
        view = st.slider(
            "view",
            min_value=int(bounds["view"][0]),
            max_value=int(bounds["view"][1]),
            value=int(row["view"]),
            key="d1_view",
        )

    with col3:
        st.markdown("**Hạng & Vị trí**")
        condition = st.slider(
            "condition",
            min_value=int(bounds["condition"][0]),
            max_value=int(bounds["condition"][1]),
            value=int(row["condition"]),
            key="d1_condition",
        )
        grade = st.slider(
            "grade",
            min_value=int(bounds["grade"][0]),
            max_value=int(bounds["grade"][1]),
            value=int(row["grade"]),
            key="d1_grade",
        )
        zip_opts = cat_options["zipcode"]
        row_zip = int(row["zipcode"])
        zip_idx = zip_opts.index(row_zip) if row_zip in zip_opts else 0
        zipcode = st.selectbox("zipcode", options=zip_opts, index=zip_idx, key="d1_zipcode")
        lat = st.number_input(
            "lat",
            min_value=float(bounds["lat"][0]),
            max_value=float(bounds["lat"][1]),
            value=float(row["lat"]),
            step=0.001,
            format="%.4f",
            key="d1_lat",
        )
        long_val = st.number_input(
            "long",
            min_value=float(bounds["long"][0]),
            max_value=float(bounds["long"][1]),
            value=float(row["long"]),
            step=0.001,
            format="%.4f",
            key="d1_long",
        )
        sqft_living15 = st.number_input(
            "sqft_living15",
            min_value=int(bounds["sqft_living15"][0]),
            max_value=int(bounds["sqft_living15"][1]),
            value=int(row["sqft_living15"]),
            step=50,
            key="d1_sqft_living15",
        )
        sqft_lot15 = st.number_input(
            "sqft_lot15",
            min_value=int(bounds["sqft_lot15"][0]),
            max_value=int(bounds["sqft_lot15"][1]),
            value=int(row["sqft_lot15"]),
            step=100,
            key="d1_sqft_lot15",
        )

    if abs((sqft_above + sqft_basement) - sqft_living) > 1e-6:
        st.warning(
            f"Lưu ý logic: `sqft_above` ({sqft_above}) + `sqft_basement` ({sqft_basement}) "
            f"= {sqft_above + sqft_basement} khác `sqft_living` ({sqft_living})."
        )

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
    """Render 16 input widgets for Indian Urban (INR Lakhs)."""
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Không gian & Kết cấu**")
        bhk = st.number_input(
            "BHK",
            min_value=int(bounds["BHK"][0]),
            max_value=int(bounds["BHK"][1]),
            value=int(row["BHK"]),
            step=1,
            key="d2_bhk",
        )
        bathrooms = st.number_input(
            "Bathrooms",
            min_value=int(bounds["Bathrooms"][0]),
            max_value=int(bounds["Bathrooms"][1]),
            value=int(row["Bathrooms"]),
            step=1,
            key="d2_bathrooms",
        )
        super_area = st.number_input(
            "Super_Area_SqFt",
            min_value=float(bounds["Super_Area_SqFt"][0]),
            max_value=float(bounds["Super_Area_SqFt"][1]),
            value=float(row["Super_Area_SqFt"]),
            step=25.0,
            key="d2_super_area",
        )
        carpet_area = st.number_input(
            "Carpet_Area_SqFt",
            min_value=float(bounds["Carpet_Area_SqFt"][0]),
            max_value=float(bounds["Carpet_Area_SqFt"][1]),
            value=float(row["Carpet_Area_SqFt"]),
            step=25.0,
            key="d2_carpet_area",
        )
        floor_num = st.number_input(
            "Floor_Number",
            min_value=int(bounds["Floor_Number"][0]),
            max_value=int(bounds["Floor_Number"][1]),
            value=int(row["Floor_Number"]),
            step=1,
            key="d2_floor_num",
        )
        total_floors = st.number_input(
            "Total_Floors",
            min_value=int(bounds["Total_Floors"][0]),
            max_value=int(bounds["Total_Floors"][1]),
            value=int(row["Total_Floors"]),
            step=1,
            key="d2_total_floors",
        )

    with col2:
        st.markdown("**Tuổi nhà & Tiện ích**")
        age_prop = st.number_input(
            "Age_of_Property",
            min_value=int(bounds["Age_of_Property"][0]),
            max_value=int(bounds["Age_of_Property"][1]),
            value=int(row["Age_of_Property"]),
            step=1,
            key="d2_age",
        )
        parking = st.selectbox(
            "Parking",
            options=[0, 1],
            index=1 if int(row["Parking"]) == 1 else 0,
            key="d2_parking",
        )
        lift = st.selectbox(
            "Lift_Available",
            options=[0, 1],
            index=1 if int(row["Lift_Available"]) == 1 else 0,
            key="d2_lift",
        )
        gated = st.selectbox(
            "Gated_Community",
            options=[0, 1],
            index=1 if int(row["Gated_Community"]) == 1 else 0,
            key="d2_gated",
        )
        dist_metro = st.number_input(
            "Distance_to_Metro_km",
            min_value=float(bounds["Distance_to_Metro_km"][0]),
            max_value=float(bounds["Distance_to_Metro_km"][1]),
            value=float(row["Distance_to_Metro_km"]),
            step=0.5,
            key="d2_dist_metro",
        )
        dist_center = st.number_input(
            "Distance_to_City_Center_km",
            min_value=float(bounds["Distance_to_City_Center_km"][0]),
            max_value=float(bounds["Distance_to_City_Center_km"][1]),
            value=float(row["Distance_to_City_Center_km"]),
            step=0.5,
            key="d2_dist_center",
        )

    with col3:
        st.markdown("**Phân loại & Thứ bậc**")
        city_opts = cat_options["City"]
        city = st.selectbox(
            "City",
            options=city_opts,
            index=city_opts.index(str(row["City"])) if str(row["City"]) in city_opts else 0,
            key="d2_city",
        )
        prop_opts = cat_options["Property_Type"]
        prop_type = st.selectbox(
            "Property_Type",
            options=prop_opts,
            index=prop_opts.index(str(row["Property_Type"])) if str(row["Property_Type"]) in prop_opts else 0,
            key="d2_prop_type",
        )
        loc_opts = ORD_D2["Locality_Type"]
        locality = st.selectbox(
            "Locality_Type",
            options=loc_opts,
            index=loc_opts.index(str(row["Locality_Type"])) if str(row["Locality_Type"]) in loc_opts else 0,
            key="d2_locality",
        )
        furn_opts = ORD_D2["Furnishing_Status"]
        furnishing = st.selectbox(
            "Furnishing_Status",
            options=furn_opts,
            index=furn_opts.index(str(row["Furnishing_Status"])) if str(row["Furnishing_Status"]) in furn_opts else 0,
            key="d2_furnishing",
        )

    if carpet_area > super_area:
        st.warning(
            f"Lưu ý logic: `Carpet_Area_SqFt` ({carpet_area:,.0f}) đang lớn hơn `Super_Area_SqFt` ({super_area:,.0f})."
        )
    if floor_num > total_floors:
        st.warning(
            f"Lưu ý logic: `Floor_Number` ({floor_num}) đang lớn hơn `Total_Floors` ({total_floors})."
        )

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
        page_title="Dự đoán Giá Bất Động Sản",
        page_icon="🏠",
        layout="wide",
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

    # Random Sample controls
    df_test = market_data["df_test"]
    if st.button("🎲 Tải nhà mẫu ngẫu nhiên từ Test", key=f"btn_random_{dataset_key}"):
        st.session_state[f"sample_idx_{dataset_key}"] = int(np.random.randint(0, len(df_test)))
        st.session_state[f"using_sample_{dataset_key}"] = True

    sample_row = _get_default_row(df_test, dataset_key)
    using_sample = st.session_state.get(f"using_sample_{dataset_key}", True)

    st.subheader(f"Thông số căn nhà — {cfg['label']}")
    if dataset_key == "d1":
        input_dict = _render_d1_inputs(sample_row, market_data["bounds"], market_data["cat_options"])
    else:
        input_dict = _render_d2_inputs(sample_row, market_data["bounds"], market_data["cat_options"])

    # Predict on current inputs
    y_pred = predict_single_house(
        model_bundle["model"],
        input_dict,
        cfg["feature_cols"],
        market_data["dtypes_map"],
    )
    lower, upper = compute_prediction_interval(y_pred, metrics["RMSLE"])

    st.markdown("---")
    st.subheader("Kết quả dự đoán")
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric("Giá dự đoán", _format_price(dataset_key, y_pred))
    with m_col2:
        st.metric(
            "Khoảng dự đoán ước lượng (~95% theo RMSLE)",
            f"{_format_price(dataset_key, lower)} – {_format_price(dataset_key, upper)}",
        )
        st.caption("Khoảng ước lượng theo sai số log trên tập Test, không phải khoảng tin cậy kiểm chứng thống kê.")
    with m_col3:
        if using_sample and cfg["target_col"] in sample_row:
            actual_val = float(sample_row[cfg["target_col"]])
            delta_val = y_pred - actual_val
            pct_diff = (delta_val / actual_val * 100.0) if actual_val > 0 else 0.0
            st.metric(
                "Giá thực tế (Mẫu Test)",
                _format_price(dataset_key, actual_val),
                delta=f"{delta_val:+,.2f} ({pct_diff:+.1f}%)",
            )

    # Visualization
    st.subheader("Trực quan hóa vị trí / phân khúc")
    if dataset_key == "d1":
        map_df = pd.DataFrame({"lat": [float(input_dict["lat"])], "lon": [float(input_dict["long"])]})
        try:
            fig_map = px.scatter_map(
                map_df,
                lat="lat",
                lon="lon",
                zoom=10,
                height=360,
                title=f"Vị trí bất động sản tại King County (Zipcode {input_dict['zipcode']})",
            )
            fig_map.update_traces(marker=dict(size=14, color="#DC2626"))
            st.plotly_chart(fig_map, use_container_width=True)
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
                    title=f"Phân phối giá {input_dict['Property_Type']} tại {input_dict['City']}",
                    labels={"Price_INR_Lakhs": "Giá (INR Lakhs)"},
                )
                fig_hist.add_vline(
                    x=y_pred,
                    line_dash="dash",
                    line_color="#DC2626",
                    annotation_text=f"Dự đoán: ₹{y_pred:.2f}L",
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            else:
                st.info("Không có dữ liệu phân khúc tương ứng trong d2_clean.csv.")


if __name__ == "__main__":
    run_app()
