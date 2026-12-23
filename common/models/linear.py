"""Mô-đun triển khai nhóm mô hình hồi quy tuyến tính (Baseline Models):
1. Linear Regression (OLS)
2. Ridge Regression (L2 Regularization)
3. Lasso Regression (L1 Regularization)

Tác giả phụ trách: Tuấn (Data & Baseline Lead)
File: common/models/linear.py
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.model_selection import KFold, cross_validate

# Đảm bảo import được module nội bộ
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from common.metrics import calculate_metrics, print_metrics_table
from d1.config_d1 import (
    NUM as NUM_D1,
    CAT as CAT_D1,
    ORD as ORD_D1,
    TARGET as TARGET_D1,
)
from d2.config_d2 import (
    NUM as NUM_D2,
    CAT as CAT_D2,
    ORD as ORD_D2,
    TARGET as TARGET_D2,
)

warnings.filterwarnings("ignore")


def build_preprocessor(num_cols, cat_cols, ord_dict=None):
    """Xây dựng bộ tiền xử lý ColumnTransformer chuẩn mực."""
    transformers = [
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            cat_cols,
        ),
    ]

    if ord_dict:
        ord_cols = list(ord_dict.keys())
        ord_categories = [ord_dict[c] for c in ord_cols]
        transformers.append((
            "ord",
            OrdinalEncoder(
                categories=ord_categories,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
            ord_cols,
        ))

    return ColumnTransformer(transformers=transformers)


def compute_vif_analysis(df_train, num_cols, dataset_name):
    """Tính toán hệ số phóng đại phương sai (VIF) cho các biến định lượng."""
    print(f"\n--- PHÂN TÍCH ĐA CỘNG TUYẾN (VIF) - {dataset_name} ---")
    df_num = df_train[num_cols].dropna()
    vif_data = []

    for i, col in enumerate(num_cols):
        try:
            vif_val = variance_inflation_factor(df_num.values, i)
        except Exception:
            vif_val = np.nan
        vif_data.append({
            "Đặc trưng": col,
            "VIF": round(vif_val, 2) if not np.isinf(vif_val) else "inf (Hoàn hảo)",
            "Mức độ cảnh báo": "Rất cao (VIF > 10)" if (np.isinf(vif_val) or vif_val > 10) else ("Đáng chú ý (5-10)" if vif_val > 5 else "An toàn (< 5)"),
        })

    vif_df = pd.DataFrame(vif_data)
    print(vif_df.to_string(index=False))
    return vif_df


def train_and_eval_linear_models(df_train, df_test, num_cols, cat_cols, ord_dict, target_col, dataset_name):
    """Huấn luyện và đo lường Linear, Ridge, Lasso trên train và test."""
    feature_cols = num_cols + cat_cols + list(ord_dict.keys())
    X_train = df_train[feature_cols]
    y_train = df_train[target_col]
    X_test = df_test[feature_cols]
    y_test = df_test[target_col]

    preprocessor = build_preprocessor(num_cols, cat_cols, ord_dict)

    # Định nghĩa 3 mô hình Baseline
    models = {
        "Linear Regression (OLS)": LinearRegression(),
        "Ridge Regression (L2)": RidgeCV(
            alphas=np.logspace(-2, 3, 20),
            cv=5,
        ),
        "Lasso Regression (L1)": LassoCV(
            alphas=np.logspace(-4, 0, 20),
            cv=5,
            max_iter=5000,
            random_state=42,
            n_jobs=-1,
        ),
    }

    all_results = []
    trained_pipelines = {}

    print(f"\n{'='*80}")
    print(f"HUẤN LUYỆN VÀ ĐÁNH GIÁ NHÓM LINEAR MODELS TRÊN {dataset_name.upper()}")
    print(f"{'='*80}")

    for m_name, model_obj in models.items():
        print(f"-> Đang huấn luyện: {m_name}...")

        # Đóng gói pipeline với TransformedTargetRegressor để fit trên ln(1+y) và predict về thang gốc
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", model_obj),
        ])

        # 1. Đo lường 5-Fold Cross Validation trên tập Train (thực nghiệm trên thang log)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_r2_scores = []
        cv_rmsle_scores = []

        for tr_idx, val_idx in kf.split(X_train):
            X_tr_fold, X_val_fold = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr_fold, y_val_fold = y_train.iloc[tr_idx], y_train.iloc[val_idx]

            pipeline.fit(X_tr_fold, np.log1p(y_tr_fold))
            y_val_pred = np.expm1(pipeline.predict(X_val_fold))

            m_val = calculate_metrics(y_val_fold, y_val_pred)
            cv_r2_scores.append(m_val["R2"])
            cv_rmsle_scores.append(m_val["RMSLE"])

        # 2. Huấn luyện toàn bộ trên Train set và đánh giá trên Test set
        t0 = time.perf_counter()
        pipeline.fit(X_train, np.log1p(y_train))
        train_time = time.perf_counter() - t0
        y_test_pred = np.expm1(pipeline.predict(X_test))

        test_metrics = calculate_metrics(
            y_test, y_test_pred, model_name=m_name, dataset_name=f"{dataset_name} (Test)"
        )
        test_metrics["Training Time (s)"] = round(float(train_time), 2)
        test_metrics["CV R2 (mean)"] = round(float(np.mean(cv_r2_scores)), 4)
        test_metrics["CV RMSLE (mean)"] = round(float(np.mean(cv_rmsle_scores)), 4)

        # Trích xuất best alpha nếu là Ridge/Lasso
        fitted_reg = pipeline.named_steps["regressor"]
        if hasattr(fitted_reg, "alpha_"):
            test_metrics["Best Alpha"] = round(float(fitted_reg.alpha_), 5)
        else:
            test_metrics["Best Alpha"] = "N/A"

        all_results.append(test_metrics)
        trained_pipelines[m_name] = pipeline

        # Phân tích triệt tiêu hệ số của Lasso
        if m_name == "Lasso Regression (L1)":
            prep = pipeline.named_steps["preprocessor"]
            feature_names = prep.get_feature_names_out()
            lasso_coefs = fitted_reg.coef_
            zero_coefs = feature_names[lasso_coefs == 0]
            non_zero_coefs = feature_names[lasso_coefs != 0]
            print(f"   [Lasso Feature Selection] Tổng số đặc trưng sau mã hóa: {len(feature_names)}")
            print(f"   [Lasso Feature Selection] Số đặc trưng được giữ lại: {len(non_zero_coefs)}")
            print(f"   [Lasso Feature Selection] Số đặc trưng bị triệt tiêu về 0: {len(zero_coefs)}")
            if len(zero_coefs) > 0:
                print(f"   [Lasso Feature Selection] Các đặc trưng bị loại: {list(zero_coefs)[:10]}")

    results_df = pd.DataFrame(all_results)
    return results_df, trained_pipelines


def run_all_linear_experiments():
    """Hàm chạy toàn bộ thí nghiệm cho Tuấn và lưu kết quả."""
    os.makedirs(os.path.join(ROOT_DIR, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT_DIR, "models"), exist_ok=True)

    # 1. Tải dữ liệu Bộ 1
    d1_train = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d1_train.csv"))
    d1_test = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d1_test.csv"))

    # 2. Tải dữ liệu Bộ 2
    d2_train = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d2_train.csv"))
    d2_test = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d2_test.csv"))

    # VIF Analysis
    vif_d1 = compute_vif_analysis(d1_train, NUM_D1, "King County")
    vif_d2 = compute_vif_analysis(d2_train, NUM_D2, "Indian Urban Housing")

    # Huấn luyện mô hình
    res_d1, pipes_d1 = train_and_eval_linear_models(
        d1_train, d1_test, NUM_D1, CAT_D1, ORD_D1, TARGET_D1, "King County (USD)"
    )
    res_d2, pipes_d2 = train_and_eval_linear_models(
        d2_train, d2_test, NUM_D2, CAT_D2, ORD_D2, TARGET_D2, "Indian Urban (Lakhs)"
    )

    combined_results = pd.concat([res_d1, res_d2], ignore_index=True)
    print_metrics_table(combined_results, title="BẢNG TỔNG HỢP HIỆU NĂNG MÔ HÌNH LINEAR / RIDGE / LASSO")

    # Lưu ra file CSV kết quả
    out_csv = os.path.join(ROOT_DIR, "results", "baseline_linear_results.csv")
    combined_results.to_csv(out_csv, index=False)
    print(f"[V] Đã lưu bảng kết quả đo lường thực nghiệm: {out_csv}")

    return combined_results


if __name__ == "__main__":
    run_all_linear_experiments()
