"""Tạo và thực thi file Jupyter Notebook cho nhóm mô hình Cây quyết định (Decision Tree & Random Forest).
File đích: notebooks/02_tree_models.ipynb
Tác giả phụ trách: Dũng (Tree Models & Visualization Lead)
"""

import asyncio
import os
import sys
import nbformat as nbf
from nbclient import NotebookClient

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK_PATH = os.path.join(ROOT_DIR, "notebooks", "02_tree_models.ipynb")

nb = nbf.v4.new_notebook()
cells = []

# Cell 1: Tiêu đề
cells.append(nbf.v4.new_markdown_cell(r"""# THỰC NGHIỆM NHÓM MÔ HÌNH DỰA TRÊN CÂY (TREE-BASED MODELS)
### Thuật toán: Decision Tree Regressor (CART) & Random Forest Regressor (Bagging)
* **Thành viên thực hiện:** Dũng (Tree Models & Visualization Lead)
* **Dữ liệu thực nghiệm:**
  1. King County House Sales (`d1_train.csv`, `d1_test.csv`) - Mục tiêu: `price` (USD)
  2. Indian Urban Housing (`d2_train.csv`, `d2_test.csv`) - Mục tiêu: `Price_INR_Lakhs` (Lakhs)
* **Nội dung thực nghiệm:**
  1. Khảo sát đường cong quá khớp (**Overfitting Curve**) theo độ sâu `max_depth` của Decision Tree.
  2. Trực quan hóa cây quyết định nông (`max_depth = 3`) minh họa cơ chế phân nhánh chia cắt không gian.
  3. Tinh chỉnh siêu tham số và đánh giá **Decision Tree (Unconstrained vs Tuned)** và **Random Forest (Tuned)** bằng 5-Fold CV + Test Set (áp dụng biến đổi mục tiêu $\ln(1+y)$).
  4. Phân tích cơ chế giảm phương sai (**Variance Reduction**) của Random Forest so với cây đơn lẻ.
  5. Phân tích mức độ quan trọng đặc trưng (**Feature Importance**), chẩn đoán phần dư (**Residual Plots**) và đối sánh với nhóm Baseline (Chương 3)."""))

# Cell 2: Import thư viện & nạp dữ liệu
cells.append(nbf.v4.new_code_cell(r"""import json
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")

# Định vị đường dẫn gốc dự án
BASE_DIR = os.path.abspath("")
if os.path.basename(BASE_DIR) == "notebooks":
    BASE_DIR = os.path.dirname(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from common.metrics import calculate_metrics, print_metrics_table
from common.plots import (
    configure_plot_style,
    plot_cv_variance_comparison,
    plot_feature_importance,
    plot_model_comparison,
    plot_overfitting_curve,
    plot_predicted_vs_actual,
    plot_residuals,
    plot_shallow_tree,
)
from common.models.trees import (
    DEPTH_GRID_CURVE,
    RANDOM_STATE,
    analyze_overfitting_curve,
    build_tree_preprocessor,
    evaluate_5fold_cv,
)
from d1.config_d1 import NUM as NUM_1, CAT as CAT_1, ORD as ORD_1, TARGET as TARGET_1
from d2.config_d2 import NUM as NUM_2, CAT as CAT_2, ORD as ORD_2, TARGET as TARGET_2

configure_plot_style()

# Đọc trực tiếp 4 file dữ liệu sạch từ data/processed/
d1_train = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d1_train.csv"))
d1_test = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d1_test.csv"))
d2_train = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d2_train.csv"))
d2_test = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d2_test.csv"))

print(f"King County  : Train = {d1_train.shape[0]:,} × {d1_train.shape[1]} | Test = {d1_test.shape[0]:,} × {d1_test.shape[1]}")
print(f"Indian Urban : Train = {d2_train.shape[0]:,} × {d2_train.shape[1]} | Test = {d2_test.shape[0]:,} × {d2_test.shape[1]}")"""))

# Cell 3: Đường cong Overfitting theo max_depth
cells.append(nbf.v4.new_markdown_cell(r"""## 1. Phân tích Hiện tượng Quá khớp (Overfitting Curve theo `max_depth`)
Khi cây quyết định phát triển tự do (`max_depth=None`), mô hình ghi nhớ từng điểm nhiễu trong tập huấn luyện ($R^2_{\text{train}} \approx 0.999$), trong khi hiệu năng trên tập kiểm chứng chéo (5-Fold CV) và tập Test sụt giảm rõ rệt."""))

cells.append(nbf.v4.new_code_cell(r"""feat_1 = NUM_1 + CAT_1 + list(ORD_1.keys())
feat_2 = NUM_2 + CAT_2 + list(ORD_2.keys())

X1_tr, y1_tr = d1_train[feat_1], d1_train[TARGET_1]
X1_te, y1_te = d1_test[feat_1], d1_test[TARGET_1]
X2_tr, y2_tr = d2_train[feat_2], d2_train[TARGET_2]
X2_te, y2_te = d2_test[feat_2], d2_test[TARGET_2]

curve_d1, best_d1 = analyze_overfitting_curve(X1_tr, y1_tr, X1_te, y1_te, NUM_1, CAT_1, ORD_1, "King County (USD)")
curve_d2, best_d2 = analyze_overfitting_curve(X2_tr, y2_tr, X2_te, y2_te, NUM_2, CAT_2, ORD_2, "Indian Urban (Lakhs)")

fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
plot_overfitting_curve(DEPTH_GRID_CURVE, curve_d1["Train_R2"].tolist(), curve_d1["CV_R2"].tolist(), curve_d1["Test_R2"].tolist(),
                       metric_name="R²", dataset_name="King County (USD)", best_depth=best_d1, ax=axes[0])
plot_overfitting_curve(DEPTH_GRID_CURVE, curve_d2["Train_R2"].tolist(), curve_d2["CV_R2"].tolist(), curve_d2["Test_R2"].tolist(),
                       metric_name="R²", dataset_name="Indian Urban (Lakhs)", best_depth=best_d2, ax=axes[1])
plt.tight_layout()
plt.show()"""))

# Cell 4: Trực quan hóa cây quyết định nông (max_depth = 3)
cells.append(nbf.v4.new_markdown_cell(r"""## 2. Trực quan hóa Cây quyết định nông (`max_depth = 3`)
Cây quyết định phân chia đệ quy không gian đặc trưng theo các ngưỡng cắt tối ưu hóa hàm chi phí MSE trên biến mục tiêu $\ln(1+y)$."""))

cells.append(nbf.v4.new_code_cell(r"""# Cây quyết định nông trên King County
shallow_d1 = Pipeline([
    ("preprocessor", build_tree_preprocessor(NUM_1, CAT_1, ORD_1)),
    ("regressor", DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE)),
]).fit(X1_tr, np.log1p(y1_tr))

plot_shallow_tree(
    shallow_d1.named_steps["regressor"],
    shallow_d1.named_steps["preprocessor"].get_feature_names_out(),
    max_depth=3,
    title="King County (USD): Cây quyết định nông (max_depth = 3)",
    figsize=(20, 8),
    show=True,
)

# Cây quyết định nông trên Indian Urban
shallow_d2 = Pipeline([
    ("preprocessor", build_tree_preprocessor(NUM_2, CAT_2, ORD_2)),
    ("regressor", DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE)),
]).fit(X2_tr, np.log1p(y2_tr))

plot_shallow_tree(
    shallow_d2.named_steps["regressor"],
    shallow_d2.named_steps["preprocessor"].get_feature_names_out(),
    max_depth=3,
    title="Indian Urban (Lakhs): Cây quyết định nông (max_depth = 3)",
    figsize=(20, 8),
    show=True,
)"""))

# Cell 5: Huấn luyện & đánh giá mô hình với bộ siêu tham số tối ưu từ GridSearchCV / RandomizedSearchCV
cells.append(nbf.v4.new_markdown_cell(r"""## 3. Huấn luyện & Đánh giá Decision Tree và Random Forest (5-Fold CV + Test)
Sử dụng bộ siêu tham số tối ưu đã được tìm kiếm qua `GridSearchCV` (Decision Tree) và `RandomizedSearchCV` (Random Forest) trong `common/models/trees.py`."""))

cells.append(nbf.v4.new_code_cell(r"""summary_json_path = os.path.join(BASE_DIR, "results", "tree_experiments_summary.json")
with open(summary_json_path, "r", encoding="utf-8") as f:
    exp_meta = json.load(f)

print("Best params King County:")
print("  - Decision Tree:", exp_meta["d1"]["dt_best_params"])
print("  - Random Forest:", exp_meta["d1"]["rf_best_params"])
print("Best params Indian Urban:")
print("  - Decision Tree:", exp_meta["d2"]["dt_best_params"])
print("  - Random Forest:", exp_meta["d2"]["rf_best_params"])

def fit_and_eval_tuned(X_tr, y_tr, X_te, y_te, num_c, cat_c, ord_d, ds_name, meta_block):
    dt_p = meta_block["dt_best_params"]
    rf_p = meta_block["rf_best_params"]
    specs = [
        ("Decision Tree (Unconstrained)", lambda: DecisionTreeRegressor(max_depth=None, random_state=RANDOM_STATE)),
        ("Decision Tree (Tuned)", lambda: DecisionTreeRegressor(random_state=RANDOM_STATE, **dt_p)),
        ("Random Forest (Tuned)", lambda: RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **rf_p)),
    ]
    rows, pipes, preds, cv_r2_dict = [], {}, {}, {}
    for name, factory in specs:
        cv_r2, cv_rmsle = evaluate_5fold_cv(factory, X_tr, y_tr, num_c, cat_c, ord_d)
        cv_r2_dict[name] = cv_r2
        pipe = Pipeline([
            ("preprocessor", build_tree_preprocessor(num_c, cat_c, ord_d)),
            ("regressor", factory()),
        ])
        t0 = time.perf_counter()
        pipe.fit(X_tr, np.log1p(y_tr))
        elapsed = time.perf_counter() - t0

        tr_pred = np.expm1(pipe.predict(X_tr))
        te_pred = np.expm1(pipe.predict(X_te))
        m_tr = calculate_metrics(y_tr, tr_pred)
        m_te = calculate_metrics(y_te, te_pred, model_name=name, dataset_name=f"{ds_name} (Test)")
        m_te["Train R2"] = m_tr["R2"]
        m_te["CV R2 (mean)"] = round(float(np.mean(cv_r2)), 4)
        m_te["CV R2 (std)"] = round(float(np.std(cv_r2)), 4)
        m_te["CV RMSLE (mean)"] = round(float(np.mean(cv_rmsle)), 4)
        m_te["Training Time (s)"] = round(float(elapsed), 2)
        rows.append(m_te)
        pipes[name] = pipe
        preds[name] = te_pred
    return pd.DataFrame(rows), pipes, preds, cv_r2_dict

res_d1, pipes_d1, preds_d1, cv_d1 = fit_and_eval_tuned(X1_tr, y1_tr, X1_te, y1_te, NUM_1, CAT_1, ORD_1, "King County (USD)", exp_meta["d1"])
res_d2, pipes_d2, preds_d2, cv_d2 = fit_and_eval_tuned(X2_tr, y2_tr, X2_te, y2_te, NUM_2, CAT_2, ORD_2, "Indian Urban (Lakhs)", exp_meta["d2"])

tree_results_df = pd.concat([res_d1, res_d2], ignore_index=True)
print_metrics_table(tree_results_df, title="BẢNG KẾT QUẢ DECISION TREE & RANDOM FOREST")
display(tree_results_df)"""))

# Cell 6: Giảm phương sai (Variance Reduction)
cells.append(nbf.v4.new_markdown_cell(r"""## 4. Phân tích Cơ chế Giảm Phương sai (Variance Reduction: Decision Tree vs Random Forest)"""))

cells.append(nbf.v4.new_code_cell(r"""plot_cv_variance_comparison(cv_d1, dataset_name="King County (USD)", metric_name="R²", show=True)
plot_cv_variance_comparison(cv_d2, dataset_name="Indian Urban (Lakhs)", metric_name="R²", show=True)"""))

# Cell 7: Feature Importance từ Random Forest
cells.append(nbf.v4.new_markdown_cell(r"""## 5. Xếp hạng Mức độ Quan trọng Đặc trưng (Feature Importance - Random Forest)"""))

cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
_, _, imp1 = plot_feature_importance(
    pipes_d1["Random Forest (Tuned)"].named_steps["preprocessor"].get_feature_names_out(),
    pipes_d1["Random Forest (Tuned)"].named_steps["regressor"].feature_importances_,
    top_n=12,
    dataset_name="King County (USD)",
    model_name="Random Forest (Tuned)",
    ax=axes[0],
)
_, _, imp2 = plot_feature_importance(
    pipes_d2["Random Forest (Tuned)"].named_steps["preprocessor"].get_feature_names_out(),
    pipes_d2["Random Forest (Tuned)"].named_steps["regressor"].feature_importances_,
    top_n=12,
    dataset_name="Indian Urban (Lakhs)",
    model_name="Random Forest (Tuned)",
    ax=axes[1],
)
plt.tight_layout()
plt.show()

print("Top 10 đặc trưng King County:")
display(imp1.head(10))
print("\nTop 10 đặc trưng Indian Urban:")
display(imp2.head(10))"""))

# Cell 8: Predicted vs Actual & Residual Diagnostics
cells.append(nbf.v4.new_markdown_cell(r"""## 6. Biểu đồ Predicted vs Actual & Chẩn đoán Phần dư (Residual Plots)"""))

cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(1, 2, figsize=(15, 6))
plot_predicted_vs_actual(y1_te, preds_d1["Random Forest (Tuned)"], "Random Forest (Tuned)", "King County (USD)", unit="Nghìn USD", scale_factor=1000.0, ax=axes[0])
plot_predicted_vs_actual(y2_te, preds_d2["Random Forest (Tuned)"], "Random Forest (Tuned)", "Indian Urban (Lakhs)", unit="Lakhs INR", scale_factor=1.0, ax=axes[1])
plt.tight_layout()
plt.show()

plot_residuals(y1_te, preds_d1["Random Forest (Tuned)"], "Random Forest (Tuned)", "King County (USD)", use_log_residual=True, show=True)
plot_residuals(y2_te, preds_d2["Random Forest (Tuned)"], "Random Forest (Tuned)", "Indian Urban (Lakhs)", use_log_residual=True, show=True)"""))

# Cell 9: So sánh với Baseline (Chương 3)
cells.append(nbf.v4.new_markdown_cell(r"""## 7. Đối sánh Hiệu năng: Nhóm Baseline (Chương 3) vs Nhóm Cây quyết định (Chương 4)"""))

cells.append(nbf.v4.new_code_cell(r"""baseline_df = pd.read_csv(os.path.join(BASE_DIR, "results", "baseline_linear_results.csv"))
cols_cmp = ["Dataset", "Model", "R2", "RMSLE", "MAE", "MAPE (%)"]
cmp_df = pd.concat([baseline_df[cols_cmp], tree_results_df[cols_cmp]], ignore_index=True)

plot_model_comparison(cmp_df, metric="R2", title="So sánh R² (Test): Baseline (Chương 3) vs Tree-based (Chương 4)", show=True)
plot_model_comparison(cmp_df, metric="RMSLE", title="So sánh RMSLE (Test, thấp hơn là tốt hơn): Baseline vs Tree-based", show=True)"""))

nb.cells = cells

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

print(">>> Đang thực thi notebook 02_tree_models.ipynb ...")
client = NotebookClient(nb, timeout=900, kernel_name="python3")
client.execute()

os.makedirs(os.path.dirname(NOTEBOOK_PATH), exist_ok=True)
with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"✓ Đã lưu notebook thành công tại: {NOTEBOOK_PATH} ({os.path.getsize(NOTEBOOK_PATH):,} bytes)")
