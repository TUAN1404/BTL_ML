"""Mô-đun triển khai nhóm mô hình dựa trên Cây quyết định (Tree-based Models):
1. Decision Tree Regressor (Unconstrained & Hyperparameter Tuned)
2. Random Forest Regressor (Bagging Ensemble - Hyperparameter Tuned)

Tác giả phụ trách: Dũng (Tree Models & Visualization Lead)
File: common/models/trees.py
"""

import json
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Đảm bảo import được các module nội bộ của dự án
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from common.metrics import calculate_metrics, print_metrics_table
from common.plots import (
    aggregate_feature_importances,
    plot_cv_variance_comparison,
    plot_feature_importance,
    plot_model_comparison,
    plot_overfitting_curve,
    plot_predicted_vs_actual,
    plot_residuals,
    plot_shallow_tree,
)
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

RANDOM_STATE = 42
DEPTH_GRID_CURVE = [2, 4, 6, 8, 10, 12, 14, 16, 20, 25, None]


def build_tree_preprocessor(num_cols, cat_cols, ord_dict=None):
    """Xây dựng ColumnTransformer dành cho nhóm mô hình Cây quyết định.

    Lưu ý: Các mô hình cây bất biến với phép biến đổi đơn điệu của biến định lượng,
    nên giữ nguyên thang đo gốc cho NUM (chỉ dùng SimpleImputer median) giúp các
    ngưỡng phân nhánh khi trực quan hóa cây dễ diễn giải theo đơn vị thực tế.
    """
    transformers = [
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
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


def evaluate_5fold_cv(regressor_factory, X_train, y_train, num_cols, cat_cols, ord_dict, n_splits=5):
    """Đánh giá mô hình bằng 5-Fold Cross Validation trên tập Train (biến đổi log1p/expm1).

    Trả về danh sách R2 và RMSLE của từng fold trên thang đo giá trị gốc.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    cv_r2_scores = []
    cv_rmsle_scores = []

    for tr_idx, val_idx in kf.split(X_train):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        pipe = Pipeline([
            ("preprocessor", build_tree_preprocessor(num_cols, cat_cols, ord_dict)),
            ("regressor", regressor_factory()),
        ])
        pipe.fit(X_tr, np.log1p(y_tr))
        y_val_pred = np.expm1(pipe.predict(X_val))

        m_val = calculate_metrics(y_val, y_val_pred)
        cv_r2_scores.append(m_val["R2"])
        cv_rmsle_scores.append(m_val["RMSLE"])

    return cv_r2_scores, cv_rmsle_scores


def analyze_overfitting_curve(
    X_train,
    y_train,
    X_test,
    y_test,
    num_cols,
    cat_cols,
    ord_dict,
    dataset_name,
    depths=None,
):
    """Khảo sát hiện tượng Overfitting của Decision Tree theo độ sâu max_depth.

    Ghi chú chuẩn mực học thuật:
    - Độ sâu tối ưu được chọn hoàn toàn dựa trên 5-Fold CV của tập Train.
    - Đường Test chỉ được tính để minh họa trực quan hiện tượng tổng quát hóa / quá khớp.
    """
    if depths is None:
        depths = DEPTH_GRID_CURVE

    records = []
    print(f"\n--- KHẢO SÁT ĐƯỜNG CONG OVERFITTING THEO max_depth ({dataset_name}) ---")

    # Tiền xử lý riêng theo từng fold trong CV để đảm bảo không rò rỉ dữ liệu
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    precomputed_folds = []
    for tr_idx, val_idx in kf.split(X_train):
        prep = build_tree_preprocessor(num_cols, cat_cols, ord_dict)
        X_tr_enc = prep.fit_transform(X_train.iloc[tr_idx])
        X_val_enc = prep.transform(X_train.iloc[val_idx])
        precomputed_folds.append((
            X_tr_enc,
            np.log1p(y_train.iloc[tr_idx].values),
            X_val_enc,
            y_train.iloc[val_idx].values,
        ))

    prep_full = build_tree_preprocessor(num_cols, cat_cols, ord_dict)
    X_train_full_enc = prep_full.fit_transform(X_train)
    X_test_full_enc = prep_full.transform(X_test)
    y_train_log = np.log1p(y_train.values)

    for d in depths:
        cv_r2_list, cv_rmsle_list = [], []
        for X_tr_enc, y_tr_log, X_val_enc, y_val_raw in precomputed_folds:
            dt_cv = DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE)
            dt_cv.fit(X_tr_enc, y_tr_log)
            y_val_pred = np.expm1(dt_cv.predict(X_val_enc))
            m_val = calculate_metrics(y_val_raw, y_val_pred)
            cv_r2_list.append(m_val["R2"])
            cv_rmsle_list.append(m_val["RMSLE"])

        dt_full = DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE)
        dt_full.fit(X_train_full_enc, y_train_log)
        y_tr_pred = np.expm1(dt_full.predict(X_train_full_enc))
        y_te_pred = np.expm1(dt_full.predict(X_test_full_enc))

        m_tr = calculate_metrics(y_train.values, y_tr_pred)
        m_te = calculate_metrics(y_test.values, y_te_pred)

        depth_label = "None" if d is None else str(d)
        rec = {
            "Dataset": dataset_name,
            "max_depth": depth_label,
            "Actual_Depth": int(dt_full.get_depth()),
            "Num_Leaves": int(dt_full.get_n_leaves()),
            "Train_R2": m_tr["R2"],
            "CV_R2": round(float(np.mean(cv_r2_list)), 4),
            "Test_R2": m_te["R2"],
            "Train_RMSLE": m_tr["RMSLE"],
            "CV_RMSLE": round(float(np.mean(cv_rmsle_list)), 4),
            "Test_RMSLE": m_te["RMSLE"],
            "Overfit_Gap_R2": round(m_tr["R2"] - float(np.mean(cv_r2_list)), 4),
        }
        records.append(rec)
        print(
            f"  max_depth={depth_label:<4} | Depth thực={rec['Actual_Depth']:>2} | Lá={rec['Num_Leaves']:>6} | "
            f"Train R2={rec['Train_R2']:.4f} | CV R2={rec['CV_R2']:.4f} | Test R2={rec['Test_R2']:.4f}"
        )

    curve_df = pd.DataFrame(records)
    best_row = curve_df.loc[curve_df["CV_R2"].idxmax()]
    best_depth = None if best_row["max_depth"] == "None" else int(best_row["max_depth"])
    print(f"  => Độ sâu tốt nhất theo 5-Fold CV R2: max_depth={best_depth} (CV R2={best_row['CV_R2']:.4f})")
    return curve_df, best_depth


def tune_decision_tree(X_train, y_train, num_cols, cat_cols, ord_dict, dataset_name):
    """Tinh chỉnh siêu tham số Decision Tree Regressor bằng GridSearchCV (5-Fold CV)."""
    print(f"\n-> Đang chạy GridSearchCV cho Decision Tree trên {dataset_name}...")
    pipe = Pipeline([
        ("preprocessor", build_tree_preprocessor(num_cols, cat_cols, ord_dict)),
        ("regressor", DecisionTreeRegressor(random_state=RANDOM_STATE)),
    ])

    param_grid = {
        "regressor__max_depth": [8, 10, 12, 15, 18, 22],
        "regressor__min_samples_split": [5, 15, 30],
        "regressor__min_samples_leaf": [2, 5, 10, 20],
        "regressor__criterion": ["squared_error", "friedman_mse"],
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",  # Trên không gian log1p(y) chính là tối ưu RMSLE
        cv=kf,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )

    t0 = time.perf_counter()
    search.fit(X_train, np.log1p(y_train))
    elapsed = time.perf_counter() - t0

    best_params = {k.replace("regressor__", ""): v for k, v in search.best_params_.items()}
    print(
        f"   [Xong trong {elapsed:.1f}s] Best CV RMSLE (log-RMSE) = {-search.best_score_:.4f} | "
        f"Best params = {best_params}"
    )
    return search.best_estimator_, best_params


def tune_random_forest(X_train, y_train, num_cols, cat_cols, ord_dict, dataset_name, n_iter=14):
    """Tinh chỉnh siêu tham số Random Forest Regressor bằng RandomizedSearchCV (5-Fold CV)."""
    print(f"\n-> Đang chạy RandomizedSearchCV ({n_iter} cấu hình × 5-Fold) cho Random Forest trên {dataset_name}...")
    pipe = Pipeline([
        ("preprocessor", build_tree_preprocessor(num_cols, cat_cols, ord_dict)),
        ("regressor", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
    ])

    param_distributions = {
        "regressor__n_estimators": [120, 200, 300],
        "regressor__max_depth": [15, 20, 25, None],
        "regressor__max_features": [0.5, 0.7, "sqrt", 1.0],
        "regressor__min_samples_leaf": [1, 2, 4, 8],
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",  # Tối ưu trực tiếp RMSLE trên không gian log1p(y)
        cv=kf,
        n_jobs=1,  # RandomForest bên trong đã dùng n_jobs=-1 để tận dụng tối đa CPU mà không tranh chấp RAM
        random_state=RANDOM_STATE,
        refit=True,
        verbose=0,
    )

    t0 = time.perf_counter()
    search.fit(X_train, np.log1p(y_train))
    elapsed = time.perf_counter() - t0

    best_params = {k.replace("regressor__", ""): v for k, v in search.best_params_.items()}
    print(
        f"   [Xong trong {elapsed:.1f}s] Best CV RMSLE (log-RMSE) = {-search.best_score_:.4f} | "
        f"Best params = {best_params}"
    )
    return search.best_estimator_, best_params


def train_and_eval_tree_models(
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
    """Chạy trọn bộ quy trình thực nghiệm Decision Tree & Random Forest cho một dataset."""
    feature_cols = num_cols + cat_cols + list(ord_dict.keys())
    X_train, y_train = df_train[feature_cols], df_train[target_col]
    X_test, y_test = df_test[feature_cols], df_test[target_col]

    print(f"\n{'='*86}")
    print(f"THỰC NGHIỆM NHÓM MÔ HÌNH CÂY QUYẾT ĐỊNH TRÊN {dataset_name.upper()}")
    print(f"{'='*86}")

    # 1. Phân tích đường cong Overfitting theo max_depth
    curve_df, best_curve_depth = analyze_overfitting_curve(
        X_train, y_train, X_test, y_test, num_cols, cat_cols, ord_dict, dataset_name
    )
    plot_overfitting_curve(
        depths=DEPTH_GRID_CURVE,
        train_scores=curve_df["Train_R2"].tolist(),
        cv_scores=curve_df["CV_R2"].tolist(),
        test_scores=curve_df["Test_R2"].tolist(),
        metric_name="R²",
        dataset_name=dataset_name,
        best_depth=best_curve_depth,
        save_path=os.path.join(figures_dir, f"{short_tag}_overfitting_curve.png"),
    )

    # 2. Trực quan hóa cây quyết định nông (max_depth = 3)
    shallow_pipe = Pipeline([
        ("preprocessor", build_tree_preprocessor(num_cols, cat_cols, ord_dict)),
        ("regressor", DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE)),
    ])
    shallow_pipe.fit(X_train, np.log1p(y_train))
    shallow_features = shallow_pipe.named_steps["preprocessor"].get_feature_names_out()
    plot_shallow_tree(
        tree_estimator=shallow_pipe.named_steps["regressor"],
        feature_names=shallow_features,
        max_depth=3,
        title=f"{dataset_name}: Trực quan hóa Cây quyết định nông (max_depth = 3, biến mục tiêu ln(1+y))",
        save_path=os.path.join(figures_dir, f"{short_tag}_shallow_tree_depth3.png"),
    )

    # 3. Đánh giá 3 cấu hình mô hình chính:
    #    (a) Decision Tree Unconstrained (minh họa Overfitting cực đoan)
    #    (b) Decision Tree Tuned (GridSearchCV)
    #    (c) Random Forest Tuned (RandomizedSearchCV)
    _, dt_best_params = tune_decision_tree(X_train, y_train, num_cols, cat_cols, ord_dict, dataset_name)
    _, rf_best_params = tune_random_forest(
        X_train, y_train, num_cols, cat_cols, ord_dict, dataset_name, n_iter=rf_n_iter
    )

    model_specs = [
        (
            "Decision Tree (Unconstrained)",
            lambda: DecisionTreeRegressor(max_depth=None, random_state=RANDOM_STATE),
            {"max_depth": None},
        ),
        (
            "Decision Tree (Tuned)",
            lambda params=dt_best_params: DecisionTreeRegressor(random_state=RANDOM_STATE, **params),
            dt_best_params,
        ),
        (
            "Random Forest (Tuned)",
            lambda params=rf_best_params: RandomForestRegressor(
                random_state=RANDOM_STATE, n_jobs=-1, **params
            ),
            rf_best_params,
        ),
    ]

    results = []
    trained_pipelines = {}
    predictions = {}
    cv_r2_map = {}
    cv_rmsle_map = {}
    tree_diagnostics = {}

    for m_name, factory, params_info in model_specs:
        print(f"\n-> Đánh giá đầy đủ (5-Fold CV + Full Train -> Test): {m_name}...")
        cv_r2_list, cv_rmsle_list = evaluate_5fold_cv(
            factory, X_train, y_train, num_cols, cat_cols, ord_dict, n_splits=5
        )
        cv_r2_map[m_name] = [round(float(x), 4) for x in cv_r2_list]
        cv_rmsle_map[m_name] = [round(float(x), 4) for x in cv_rmsle_list]

        pipe = Pipeline([
            ("preprocessor", build_tree_preprocessor(num_cols, cat_cols, ord_dict)),
            ("regressor", factory()),
        ])
        t0 = time.perf_counter()
        pipe.fit(X_train, np.log1p(y_train))
        train_time = time.perf_counter() - t0

        y_train_pred = np.expm1(pipe.predict(X_train))
        y_test_pred = np.expm1(pipe.predict(X_test))

        train_metrics = calculate_metrics(y_train, y_train_pred, model_name=m_name, dataset_name=dataset_name)
        test_metrics = calculate_metrics(
            y_test, y_test_pred, model_name=m_name, dataset_name=f"{dataset_name} (Test)"
        )
        test_metrics["Train R2"] = train_metrics["R2"]
        test_metrics["CV R2 (mean)"] = round(float(np.mean(cv_r2_list)), 4)
        test_metrics["CV R2 (std)"] = round(float(np.std(cv_r2_list)), 4)
        test_metrics["CV RMSLE (mean)"] = round(float(np.mean(cv_rmsle_list)), 4)
        test_metrics["CV RMSLE (std)"] = round(float(np.std(cv_rmsle_list)), 4)
        test_metrics["Training Time (s)"] = round(float(train_time), 2)
        test_metrics["Best Params"] = json.dumps(params_info, ensure_ascii=False)

        reg = pipe.named_steps["regressor"]
        if isinstance(reg, DecisionTreeRegressor):
            tree_diagnostics[m_name] = {
                "actual_depth": int(reg.get_depth()),
                "num_leaves": int(reg.get_n_leaves()),
            }
        elif isinstance(reg, RandomForestRegressor):
            depths_rf = [est.get_depth() for est in reg.estimators_]
            leaves_rf = [est.get_n_leaves() for est in reg.estimators_]
            tree_diagnostics[m_name] = {
                "n_estimators": int(len(reg.estimators_)),
                "mean_depth": round(float(np.mean(depths_rf)), 1),
                "mean_leaves": round(float(np.mean(leaves_rf)), 1),
            }

        results.append(test_metrics)
        trained_pipelines[m_name] = pipe
        predictions[m_name] = y_test_pred

        print(
            f"   Train R2={test_metrics['Train R2']:.4f} | CV R2={test_metrics['CV R2 (mean)']:.4f} ± {test_metrics['CV R2 (std)']:.4f} | "
            f"Test R2={test_metrics['R2']:.4f} | Test RMSLE={test_metrics['RMSLE']:.4f} | "
            f"Test MAE={test_metrics['MAE']:,.2f} | MAPE={test_metrics['MAPE (%)']:.2f}% | Time={train_time:.2f}s"
        )

    # 4. Vẽ biểu đồ Giảm phương sai (CV Variance Reduction: DT vs RF)
    plot_cv_variance_comparison(
        cv_scores_dict=cv_r2_map,
        dataset_name=dataset_name,
        metric_name="R²",
        save_path=os.path.join(figures_dir, f"{short_tag}_dt_vs_rf_variance.png"),
    )

    # 5. Vẽ biểu đồ Predicted vs Actual & Residual Plots cho DT Tuned và RF Tuned
    plot_predicted_vs_actual(
        y_test,
        predictions["Decision Tree (Tuned)"],
        model_name="Decision Tree (Tuned)",
        dataset_name=dataset_name,
        unit=unit_label,
        scale_factor=scale_factor,
        save_path=os.path.join(figures_dir, f"{short_tag}_dt_predicted_vs_actual.png"),
    )
    plot_predicted_vs_actual(
        y_test,
        predictions["Random Forest (Tuned)"],
        model_name="Random Forest (Tuned)",
        dataset_name=dataset_name,
        unit=unit_label,
        scale_factor=scale_factor,
        save_path=os.path.join(figures_dir, f"{short_tag}_rf_predicted_vs_actual.png"),
    )
    plot_residuals(
        y_test,
        predictions["Random Forest (Tuned)"],
        model_name="Random Forest (Tuned)",
        dataset_name=dataset_name,
        unit=unit_label,
        scale_factor=scale_factor,
        use_log_residual=True,
        save_path=os.path.join(figures_dir, f"{short_tag}_rf_residuals.png"),
    )

    # 6. Biểu đồ & bảng Feature Importance từ Random Forest
    rf_pipe = trained_pipelines["Random Forest (Tuned)"]
    rf_feat_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
    rf_importances = rf_pipe.named_steps["regressor"].feature_importances_

    _, _, imp_agg_df = plot_feature_importance(
        feature_names=rf_feat_names,
        importances=rf_importances,
        top_n=15,
        dataset_name=dataset_name,
        model_name="Random Forest (Tuned)",
        aggregate_categorical=True,
        save_path=os.path.join(figures_dir, f"{short_tag}_rf_feature_importance.png"),
    )
    imp_agg_df.insert(0, "Dataset", dataset_name)
    imp_agg_df["Importance (%)"] = (imp_agg_df["Importance"] * 100.0).round(2)

    meta = {
        "dataset": dataset_name,
        "best_curve_depth": best_curve_depth,
        "dt_best_params": dt_best_params,
        "rf_best_params": rf_best_params,
        "cv_r2_folds": cv_r2_map,
        "cv_rmsle_folds": cv_rmsle_map,
        "tree_diagnostics": tree_diagnostics,
    }
    return pd.DataFrame(results), curve_df, imp_agg_df, trained_pipelines, meta


def run_all_tree_experiments(rf_n_iter_d1=14, rf_n_iter_d2=12):
    """Chạy toàn bộ thí nghiệm Decision Tree & Random Forest trên cả 2 dataset và xuất kết quả."""
    results_dir = os.path.join(ROOT_DIR, "results")
    figures_dir = os.path.join(results_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Tải trực tiếp 4 file dữ liệu sạch từ data/processed/
    d1_train = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d1_train.csv"))
    d1_test = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d1_test.csv"))
    d2_train = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d2_train.csv"))
    d2_test = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "d2_test.csv"))

    # Thực nghiệm Bộ 1: King County
    res_d1, curve_d1, imp_d1, _, meta_d1 = train_and_eval_tree_models(
        df_train=d1_train,
        df_test=d1_test,
        num_cols=NUM_D1,
        cat_cols=CAT_D1,
        ord_dict=ORD_D1,
        target_col=TARGET_D1,
        dataset_name="King County (USD)",
        short_tag="d1",
        unit_label="Nghìn USD",
        scale_factor=1000.0,
        figures_dir=figures_dir,
        rf_n_iter=rf_n_iter_d1,
    )

    # Thực nghiệm Bộ 2: Indian Urban Housing
    res_d2, curve_d2, imp_d2, _, meta_d2 = train_and_eval_tree_models(
        df_train=d2_train,
        df_test=d2_test,
        num_cols=NUM_D2,
        cat_cols=CAT_D2,
        ord_dict=ORD_D2,
        target_col=TARGET_D2,
        dataset_name="Indian Urban (Lakhs)",
        short_tag="d2",
        unit_label="Lakhs INR",
        scale_factor=1.0,
        figures_dir=figures_dir,
        rf_n_iter=rf_n_iter_d2,
    )

    # Tổng hợp & lưu các file CSV kết quả
    combined_results = pd.concat([res_d1, res_d2], ignore_index=True)
    combined_curves = pd.concat([curve_d1, curve_d2], ignore_index=True)
    combined_imp = pd.concat([imp_d1, imp_d2], ignore_index=True)

    print_metrics_table(
        combined_results[["Dataset", "Model", "Train R2", "CV R2 (mean)", "CV R2 (std)", "R2", "RMSLE", "MAE", "MAPE (%)", "Training Time (s)"]],
        title="BẢNG TỔNG HỢP HIỆU NĂNG MÔ HÌNH DECISION TREE & RANDOM FOREST",
    )

    out_results_csv = os.path.join(results_dir, "tree_models_results.csv")
    out_curves_csv = os.path.join(results_dir, "tree_overfitting_curves.csv")
    out_imp_csv = os.path.join(results_dir, "rf_feature_importances.csv")
    out_meta_json = os.path.join(results_dir, "tree_experiments_summary.json")

    combined_results.to_csv(out_results_csv, index=False)
    combined_curves.to_csv(out_curves_csv, index=False)
    combined_imp.to_csv(out_imp_csv, index=False)
    with open(out_meta_json, "w", encoding="utf-8") as f:
        json.dump({"d1": meta_d1, "d2": meta_d2}, f, ensure_ascii=False, indent=2)

    # Vẽ biểu đồ đối sánh tổng hợp (Baseline Chương 3 vs Tree-based Chương 4)
    baseline_csv = os.path.join(results_dir, "baseline_linear_results.csv")
    if os.path.exists(baseline_csv):
        df_base = pd.read_csv(baseline_csv)
        cols_cmp = ["Dataset", "Model", "R2", "RMSLE", "MAE", "MAPE (%)"]
        df_cmp = pd.concat([df_base[cols_cmp], combined_results[cols_cmp]], ignore_index=True)
        plot_model_comparison(
            df_cmp,
            metric="R2",
            title="Đối sánh Hệ số xác định R² (Test): Baseline (Chương 3) vs Tree-based (Chương 4)",
            save_path=os.path.join(figures_dir, "comparison_baseline_vs_trees_r2.png"),
        )
        plot_model_comparison(
            df_cmp,
            metric="RMSLE",
            title="Đối sánh Sai số RMSLE (Test, thấp hơn là tốt hơn): Baseline vs Tree-based",
            save_path=os.path.join(figures_dir, "comparison_baseline_vs_trees_rmsle.png"),
        )

    print(f"[V] Đã lưu bảng kết quả mô hình cây : {out_results_csv}")
    print(f"[V] Đã lưu số liệu đường cong depth : {out_curves_csv}")
    print(f"[V] Đã lưu Feature Importance (RF)  : {out_imp_csv}")
    print(f"[V] Đã lưu toàn bộ biểu đồ PNG tại  : {figures_dir}")
    return combined_results, combined_curves, combined_imp


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")
    run_all_tree_experiments()
