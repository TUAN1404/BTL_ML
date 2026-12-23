"""Thí nghiệm cải tiến chuyên môn (độc lập, không làm thay đổi data/processed/):
1. Đối chứng Không Log vs Có Log1p(y) (Ablation Study 1)
2. Tạo đặc trưng không gian & hàng xóm (Feature Engineering - Ablation Study 2)
3. Kết hợp đa mô hình Stacking Ensemble (Ridge + RandomForest + HistGradientBoosting)
4. Dự đoán khoảng giá thật bằng Quantile Regression (10% - 50% - 90%) & kiểm chứng độ bao phủ
5. Biểu đồ Learning Curve (phân tích Bias/Variance)

Kết quả xuất ra:
- results/improvements_log_ablation.csv
- results/improvements_fe_ablation.csv
- results/improvements_stacking.csv
- results/improvements_quantile.csv
- results/figures/learning_curves_d1_d2.png
- results/figures/quantile_intervals_d1_d2.png
"""

from __future__ import annotations

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from common.metrics import calculate_metrics
from d1.config_d1 import CAT as CAT_D1, NUM as NUM_D1, ORD as ORD_D1, TARGET as TARGET_D1
from d2.config_d2 import CAT as CAT_D2, NUM as NUM_D2, ORD as ORD_D2, TARGET as TARGET_D2


def build_preprocessor(num_cols, cat_cols, ord_dict):
    transformers = [
        (
            "num",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
            list(num_cols),
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            list(cat_cols),
        ),
    ]
    if ord_dict:
        ord_cols = list(ord_dict.keys())
        ord_cats = [ord_dict[c] for c in ord_cols]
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
    return ColumnTransformer(transformers=transformers, remainder="drop")


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def add_d1_engineered_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    out["dist_seattle_km"] = haversine_km(out["lat"], out["long"], 47.6062, -122.3321)
    out["dist_bellevue_km"] = haversine_km(out["lat"], out["long"], 47.6101, -122.2015)
    out["living_vs_neighbors"] = out["sqft_living"] / (out["sqft_living15"] + 1.0)
    out["lot_vs_neighbors"] = out["sqft_lot"] / (out["sqft_lot15"] + 1.0)
    out["building_density"] = out["sqft_living"] / (out["sqft_lot"] + 1.0)
    out["bath_per_bed"] = out["bathrooms"] / (out["bedrooms"] + 0.5)
    new_cols = [
        "dist_seattle_km",
        "dist_bellevue_km",
        "living_vs_neighbors",
        "lot_vs_neighbors",
        "building_density",
        "bath_per_bed",
    ]
    return out, new_cols


def add_d2_engineered_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    out["carpet_ratio"] = out["Carpet_Area_SqFt"] / (out["Super_Area_SqFt"] + 1.0)
    out["floor_ratio"] = out["Floor_Number"] / (out["Total_Floors"] + 1.0)
    out["area_per_bhk"] = out["Super_Area_SqFt"] / (out["BHK"] + 0.5)
    out["metro_city_ratio"] = out["Distance_to_Metro_km"] / (out["Distance_to_City_Center_km"] + 0.5)
    new_cols = ["carpet_ratio", "floor_ratio", "area_per_bhk", "metro_city_ratio"]
    return out, new_cols


def run_log_ablation(d1_tr, d1_te, d2_tr, d2_te) -> pd.DataFrame:
    print("\n[1/5] Chạy thí nghiệm đối chứng Không Log vs Có Log1p...")
    rows = []
    configs = [
        ("King County (USD)", d1_tr, d1_te, NUM_D1, CAT_D1, ORD_D1, TARGET_D1, 0.01833),
        ("Indian Urban (Lakhs)", d2_tr, d2_te, NUM_D2, CAT_D2, ORD_D2, TARGET_D2, 0.37927),
    ]
    for name, tr, te, num_c, cat_c, ord_d, tgt, alpha in configs:
        feats = num_c + cat_c + list(ord_d.keys())
        X_tr, y_tr = tr[feats], tr[tgt]
        X_te, y_te = te[feats], te[tgt]

        # Không Log
        p_raw = Pipeline([("prep", build_preprocessor(num_c, cat_c, ord_d)), ("reg", Ridge(alpha=alpha))])
        t0 = time.perf_counter()
        p_raw.fit(X_tr, y_tr)
        t_raw = round(time.perf_counter() - t0, 2)
        pred_raw = p_raw.predict(X_te)
        neg_cnt = int((pred_raw < 0).sum())
        m_raw = calculate_metrics(y_te, pred_raw, model_name="Ridge (Không Log)", dataset_name=name)
        m_raw["Negative Predictions"] = neg_cnt
        m_raw["Training Time (s)"] = t_raw
        rows.append(m_raw)

        # Có Log1p
        p_log = TransformedTargetRegressor(
            regressor=Pipeline([("prep", build_preprocessor(num_c, cat_c, ord_d)), ("reg", Ridge(alpha=alpha))]),
            func=np.log1p,
            inverse_func=np.expm1,
        )
        t0 = time.perf_counter()
        p_log.fit(X_tr, y_tr)
        t_log = round(time.perf_counter() - t0, 2)
        pred_log = p_log.predict(X_te)
        m_log = calculate_metrics(y_te, pred_log, model_name="Ridge (Có Log1p)", dataset_name=name)
        m_log["Negative Predictions"] = int((pred_log < 0).sum())
        m_log["Training Time (s)"] = t_log
        rows.append(m_log)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(os.path.join(ROOT_DIR, "results", "improvements_log_ablation.csv"), index=False)
    print(df_res[["Dataset", "Model", "R2", "RMSE", "RMSLE", "MAPE (%)", "Negative Predictions"]].to_string(index=False))
    return df_res


def run_fe_ablation(d1_tr, d1_te, d2_tr, d2_te) -> pd.DataFrame:
    print("\n[2/5] Chạy thí nghiệm Feature Engineering (Trước FE vs Sau FE)...")
    rows = []

    d1_tr_fe, d1_new = add_d1_engineered_features(d1_tr)
    d1_te_fe, _ = add_d1_engineered_features(d1_te)

    d2_tr_fe, d2_new = add_d2_engineered_features(d2_tr)
    d2_te_fe, _ = add_d2_engineered_features(d2_te)

    exps = [
        ("King County (USD)", "Trước FE (Gốc)", d1_tr, d1_te, NUM_D1, CAT_D1, ORD_D1, TARGET_D1),
        ("King County (USD)", "Sau FE (+6 đặc trưng không gian/hàng xóm)", d1_tr_fe, d1_te_fe, NUM_D1 + d1_new, CAT_D1, ORD_D1, TARGET_D1),
        ("Indian Urban (Lakhs)", "Trước FE (Gốc)", d2_tr, d2_te, NUM_D2, CAT_D2, ORD_D2, TARGET_D2),
        ("Indian Urban (Lakhs)", "Sau FE (+4 đặc trưng tỉ lệ căn hộ)", d2_tr_fe, d2_te_fe, NUM_D2 + d2_new, CAT_D2, ORD_D2, TARGET_D2),
    ]

    for ds_name, label, tr, te, num_c, cat_c, ord_d, tgt in exps:
        feats = num_c + cat_c + list(ord_d.keys())
        X_tr, y_tr = tr[feats], tr[tgt]
        X_te, y_te = te[feats], te[tgt]

        hgb = TransformedTargetRegressor(
            regressor=Pipeline([
                ("prep", build_preprocessor(num_c, cat_c, ord_d)),
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        max_iter=400,
                        learning_rate=0.05,
                        max_leaf_nodes=63 if "King" in ds_name else 31,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        random_state=42,
                    ),
                ),
            ]),
            func=np.log1p,
            inverse_func=np.expm1,
        )
        t0 = time.perf_counter()
        hgb.fit(X_tr, y_tr)
        t_fit = round(time.perf_counter() - t0, 2)
        pred = hgb.predict(X_te)
        m = calculate_metrics(y_te, pred, model_name=f"HistGB — {label}", dataset_name=ds_name)
        m["Training Time (s)"] = t_fit
        rows.append(m)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(os.path.join(ROOT_DIR, "results", "improvements_fe_ablation.csv"), index=False)
    print(df_res[["Dataset", "Model", "R2", "RMSE", "RMSLE", "MAE", "MAPE (%)", "Training Time (s)"]].to_string(index=False))
    return df_res


def run_stacking_ensemble(d1_tr, d1_te, d2_tr, d2_te) -> pd.DataFrame:
    print("\n[3/5] Huấn luyện Stacking Ensemble (Ridge + RandomForest + HistGradientBoosting)...")
    rows = []

    d1_tr_fe, d1_new = add_d1_engineered_features(d1_tr)
    d1_te_fe, _ = add_d1_engineered_features(d1_te)
    d2_tr_fe, d2_new = add_d2_engineered_features(d2_tr)
    d2_te_fe, _ = add_d2_engineered_features(d2_te)

    configs = [
        ("King County (USD)", "Stacking (Gốc)", d1_tr, d1_te, NUM_D1, CAT_D1, ORD_D1, TARGET_D1, 0.01833),
        ("King County (USD)", "Stacking (+FE)", d1_tr_fe, d1_te_fe, NUM_D1 + d1_new, CAT_D1, ORD_D1, TARGET_D1, 0.01833),
        ("Indian Urban (Lakhs)", "Stacking (Gốc)", d2_tr, d2_te, NUM_D2, CAT_D2, ORD_D2, TARGET_D2, 0.37927),
        ("Indian Urban (Lakhs)", "Stacking (+FE)", d2_tr_fe, d2_te_fe, NUM_D2 + d2_new, CAT_D2, ORD_D2, TARGET_D2, 0.37927),
    ]

    for ds_name, label, tr, te, num_c, cat_c, ord_d, tgt, alpha in configs:
        feats = num_c + cat_c + list(ord_d.keys())
        X_tr, y_tr = tr[feats], tr[tgt]
        X_te, y_te = te[feats], te[tgt]

        base_estimators = [
            ("ridge", Ridge(alpha=alpha)),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=120,
                    max_depth=20 if "King" in ds_name else 15,
                    min_samples_leaf=2 if "King" in ds_name else 8,
                    max_features=0.7 if "King" in ds_name else 0.5,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
            (
                "hgb",
                HistGradientBoostingRegressor(
                    max_iter=400,
                    learning_rate=0.05,
                    max_leaf_nodes=63 if "King" in ds_name else 31,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
            (
                "et",
                ExtraTreesRegressor(
                    n_estimators=100,
                    max_depth=20 if "King" in ds_name else 15,
                    min_samples_leaf=3 if "King" in ds_name else 8,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]

        stacker = StackingRegressor(
            estimators=base_estimators,
            final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
            cv=3,
            n_jobs=-1,
        )

        pipe = TransformedTargetRegressor(
            regressor=Pipeline([("prep", build_preprocessor(num_c, cat_c, ord_d)), ("stack", stacker)]),
            func=np.log1p,
            inverse_func=np.expm1,
        )
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        t_fit = round(time.perf_counter() - t0, 2)
        pred = pipe.predict(X_te)
        m = calculate_metrics(y_te, pred, model_name=label, dataset_name=ds_name)
        m["Training Time (s)"] = t_fit
        rows.append(m)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(os.path.join(ROOT_DIR, "results", "improvements_stacking.csv"), index=False)
    print(df_res[["Dataset", "Model", "R2", "RMSE", "RMSLE", "MAE", "MAPE (%)", "Training Time (s)"]].to_string(index=False))
    return df_res


def run_quantile_intervals(d1_tr, d1_te, d2_tr, d2_te) -> pd.DataFrame:
    print("\n[4/5] Huấn luyện Quantile Regression (10% - 50% - 90%) & kiểm chứng độ bao phủ...")
    rows = []
    plot_data = {}

    configs = [
        ("King County (USD)", d1_tr, d1_te, NUM_D1, CAT_D1, ORD_D1, TARGET_D1),
        ("Indian Urban (Lakhs)", d2_tr, d2_te, NUM_D2, CAT_D2, ORD_D2, TARGET_D2),
    ]

    for ds_name, tr, te, num_c, cat_c, ord_d, tgt in configs:
        feats = num_c + cat_c + list(ord_d.keys())
        X_tr, y_tr = tr[feats], tr[tgt]
        X_te, y_te = te[feats], te[tgt]

        prep = build_preprocessor(num_c, cat_c, ord_d)
        X_tr_enc = prep.fit_transform(X_tr)
        X_te_enc = prep.transform(X_te)
        y_tr_log = np.log1p(y_tr.values)

        preds = {}
        t0 = time.perf_counter()
        for q in (0.10, 0.50, 0.90):
            reg = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=25,
                random_state=42,
            )
            reg.fit(X_tr_enc, y_tr_log)
            preds[q] = np.expm1(reg.predict(X_te_enc))
        t_fit = round(time.perf_counter() - t0, 2)

        y_true = y_te.values
        lower = np.minimum(preds[0.10], preds[0.50])
        upper = np.maximum(preds[0.90], preds[0.50])
        covered = (y_true >= lower) & (y_true <= upper)
        coverage_pct = round(float(covered.mean() * 100.0), 2)
        mean_width = round(float(np.mean(upper - lower)), 2)
        rel_width_pct = round(float(np.mean((upper - lower) / np.maximum(preds[0.50], 1e-6)) * 100.0), 2)

        m_med = calculate_metrics(y_true, preds[0.50], model_name="Quantile HistGB (q=0.50)", dataset_name=ds_name)
        rows.append({
            "Dataset": ds_name,
            "Target Coverage (%)": 80.0,
            "Empirical Coverage (%)": coverage_pct,
            "Median R2": m_med["R2"],
            "Median RMSLE": m_med["RMSLE"],
            "Mean Interval Width": mean_width,
            "Relative Width (% of Median)": rel_width_pct,
            "Training Time (s)": t_fit,
        })
        plot_data[ds_name] = (y_true, preds[0.50], lower, upper, coverage_pct)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(os.path.join(ROOT_DIR, "results", "improvements_quantile.csv"), index=False)
    print(df_res.to_string(index=False))

    # Vẽ biểu đồ minh họa khoảng giá 60 mẫu ngẫu nhiên trên tập Test
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    rng = np.random.default_rng(42)
    for ax, (ds_name, (yt, ym, lo, hi, cov)) in zip(axes, plot_data.items()):
        idx = rng.choice(len(yt), size=50, replace=False)
        order = np.argsort(ym[idx])
        idx = idx[order]
        x = np.arange(len(idx))
        scale = 1e3 if "King" in ds_name else 1.0
        unit = "x1,000 USD" if "King" in ds_name else "Lakhs INR"

        ax.fill_between(x, lo[idx] / scale, hi[idx] / scale, color="steelblue", alpha=0.25, label="Khoảng dự đoán 10%–90%")
        ax.plot(x, ym[idx] / scale, color="navy", lw=1.6, label="Trung vị dự đoán (q=50%)")
        ax.scatter(x, yt[idx] / scale, color="crimson", s=18, zorder=5, label="Giá thực tế")
        ax.set_title(f"{ds_name} — Độ bao phủ thực tế: {cov:.1f}% (Mục tiêu 80%)")
        ax.set_xlabel("50 căn nhà mẫu (sắp xếp theo giá dự đoán tăng dần)")
        ax.set_ylabel(f"Giá ({unit})")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(ROOT_DIR, "results", "figures", "quantile_intervals_d1_d2.png")
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"✓ Đã lưu biểu đồ Quantile Intervals: {fig_path}")
    return df_res


def run_learning_curves(d1_tr, d2_tr) -> None:
    print("\n[5/5] Vẽ biểu đồ Learning Curves (phân tích Bias/Variance)...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    train_sizes = np.linspace(0.2, 1.0, 5)

    configs = [
        ("King County (USD)", d1_tr, NUM_D1, CAT_D1, ORD_D1, TARGET_D1),
        ("Indian Urban (Lakhs)", d2_tr, NUM_D2, CAT_D2, ORD_D2, TARGET_D2),
    ]

    for ax, (ds_name, tr, num_c, cat_c, ord_d, tgt) in zip(axes, configs):
        feats = num_c + cat_c + list(ord_d.keys())
        X_tr = tr[feats]
        y_tr_log = np.log1p(tr[tgt].values)

        pipe = Pipeline([
            ("prep", build_preprocessor(num_c, cat_c, ord_d)),
            (
                "reg",
                HistGradientBoostingRegressor(
                    max_iter=250,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    min_samples_leaf=25,
                    random_state=42,
                ),
            ),
        ])

        sizes, tr_scores, val_scores = learning_curve(
            pipe,
            X_tr,
            y_tr_log,
            train_sizes=train_sizes,
            cv=3,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        tr_rmsle = -tr_scores.mean(axis=1)
        val_rmsle = -val_scores.mean(axis=1)
        val_std = val_scores.std(axis=1)

        ax.plot(sizes, tr_rmsle, "o-", color="royalblue", label="Train RMSLE")
        ax.plot(sizes, val_rmsle, "s-", color="darkorange", label="Validation RMSLE (3-Fold CV)")
        ax.fill_between(sizes, val_rmsle - val_std, val_rmsle + val_std, color="darkorange", alpha=0.15)
        ax.set_title(f"Learning Curve — {ds_name}")
        ax.set_xlabel("Số mẫu huấn luyện")
        ax.set_ylabel("RMSLE (càng thấp càng tốt)")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(ROOT_DIR, "results", "figures", "learning_curves_d1_d2.png")
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"✓ Đã lưu biểu đồ Learning Curves: {fig_path}")


def main():
    d1_tr = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d1_train.csv"))
    d1_te = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d1_test.csv"))
    d2_tr = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d2_train.csv"))
    d2_te = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d2_test.csv"))

    run_log_ablation(d1_tr, d1_te, d2_tr, d2_te)
    run_fe_ablation(d1_tr, d1_te, d2_tr, d2_te)
    run_stacking_ensemble(d1_tr, d1_te, d2_tr, d2_te)
    run_quantile_intervals(d1_tr, d1_te, d2_tr, d2_te)
    run_learning_curves(d1_tr, d2_tr)
    print("\n=== HOÀN TẤT TOÀN BỘ 5 THÍ NGHIỆM CẢI TIẾN! ===")


if __name__ == "__main__":
    main()
