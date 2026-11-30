"""Tạo file Jupyter Notebook gọn nhẹ, chuyên biệt thuần túy cho CHẠY MODEL BASELINE
File đích: notebooks/01_baseline_models.ipynb
"""

import os
import sys
import asyncio
import nbformat as nbf
from nbclient import NotebookClient

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK_PATH = os.path.join(ROOT_DIR, "notebooks", "01_baseline_models.ipynb")

nb = nbf.v4.new_notebook()
cells = []

# Cell 1: Tiêu đề ngắn gọn
cells.append(nbf.v4.new_markdown_cell(r"""# THỰC NGHIỆM MÔ HÌNH HỒI QUY TUYẾN TÍNH CƠ SỞ (BASELINE)
### Nhóm mô hình: Linear Regression (OLS), RidgeCV ($L_2$), LassoCV ($L_1$)
* **Thành viên thực hiện:** Tuấn (Data & Baseline Lead)
* **Dữ liệu thực nghiệm:** 
  1. King County House Sales (`d1_train.csv`, `d1_test.csv`) - Mục tiêu: `price` (USD)
  2. Indian Urban Housing (`d2_train.csv`, `d2_test.csv`) - Mục tiêu: `Price_INR_Lakhs` (Lakhs)
* **Quy trình:** Log1p Target $\rightarrow$ Pipeline Preprocessing $\rightarrow$ 5-Fold Cross Validation $\rightarrow$ Test Evaluation $\rightarrow$ Residual Diagnostics."""))

# Cell 2: Import thư viện
cells.append(nbf.v4.new_code_cell(r"""import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Thống kê & Machine Learning
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV

# Cấu hình thẩm mỹ hiển thị
warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["figure.figsize"] = (12, 5)

# Định vị đường dẫn gốc
BASE_DIR = os.path.abspath("")
if os.path.basename(BASE_DIR) == "notebooks":
    BASE_DIR = os.path.dirname(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from common.metrics import calculate_metrics, print_metrics_table
from d1.config_d1 import NUM as NUM_1, CAT as CAT_1, ORD as ORD_1, TARGET as TARGET_1
from d2.config_d2 import NUM as NUM_2, CAT as CAT_2, ORD as ORD_2, TARGET as TARGET_2

print("✓ Đã nạp thành công các thư viện và mô-đun cấu hình.")"""))

# Cell 3: Nạp dữ liệu processed
cells.append(nbf.v4.new_code_cell(r"""# Nạp dữ liệu đã xử lý sạch từ data/processed/
d1_train = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d1_train.csv"))
d1_test = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d1_test.csv"))
d2_train = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d2_train.csv"))
d2_test = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d2_test.csv"))

print(f"King County  : Train = {d1_train.shape[0]:,} dòng × {d1_train.shape[1]} cột | Test = {d1_test.shape[0]:,} dòng × {d1_test.shape[1]} cột")
print(f"Indian Urban : Train = {d2_train.shape[0]:,} dòng × {d2_train.shape[1]} cột | Test = {d2_test.shape[0]:,} dòng × {d2_test.shape[1]} cột")"""))

# Cell 4: Kiểm tra Đa cộng tuyến (VIF)
cells.append(nbf.v4.new_markdown_cell(r"""## 1. Kiểm tra Đa cộng tuyến (Variance Inflation Factor - VIF)"""))

cells.append(nbf.v4.new_code_cell(r"""def compute_vif(df, num_cols):
    df_clean = df[num_cols].dropna()
    vif_records = []
    for i, col in enumerate(num_cols):
        try:
            val = variance_inflation_factor(df_clean.values, i)
        except Exception:
            val = np.nan
        vif_records.append({"Đặc trưng": col, "VIF": val})
    res_df = pd.DataFrame(vif_records)
    res_df["Đánh giá"] = res_df["VIF"].apply(
        lambda x: "inf (Đa cộng tuyến hoàn hảo)" if np.isinf(x) else ("Rất cao (> 10)" if x > 10 else ("Đáng chú ý (5-10)" if x > 5 else "An toàn (< 5)"))
    )
    return res_df.sort_values(by="VIF", ascending=False).reset_index(drop=True)

print("--- TOP VIF KING COUNTY (sqft_living = sqft_above + sqft_basement) ---")
display(compute_vif(d1_train, NUM_1).head(6))

print("\n--- TOP VIF INDIAN URBAN (Super_Area vs Carpet_Area) ---")
display(compute_vif(d2_train, NUM_2).head(6))"""))

# Cell 5: Huấn luyện và Đánh giá Baseline Models
cells.append(nbf.v4.new_markdown_cell(r"""## 2. Huấn luyện và Đánh giá Mô hình (OLS, RidgeCV, LassoCV)"""))

cells.append(nbf.v4.new_code_cell(r"""def build_pipeline(regressor, num_cols, cat_cols, ord_dict):
    transformers = [
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ]
    if ord_dict:
        ord_cols = list(ord_dict.keys())
        ord_cats = [ord_dict[c] for c in ord_cols]
        transformers.append(("ord", OrdinalEncoder(categories=ord_cats, handle_unknown="use_encoded_value", unknown_value=-1), ord_cols))
    
    return Pipeline([
        ("preprocessor", ColumnTransformer(transformers=transformers)),
        ("regressor", regressor)
    ])

def run_experiment(df_train, df_test, num_cols, cat_cols, ord_dict, target_col, dataset_name):
    features = num_cols + cat_cols + list(ord_dict.keys())
    X_train, y_train = df_train[features], df_train[target_col]
    X_test, y_test = df_test[features], df_test[target_col]
    
    models = {
        "Linear Regression (OLS)": LinearRegression(),
        "Ridge Regression (L2)": RidgeCV(alphas=np.logspace(-2, 3, 20), cv=5),
        "Lasso Regression (L1)": LassoCV(alphas=np.logspace(-4, 0, 20), cv=5, max_iter=5000, random_state=42)
    }
    
    results = []
    saved_models = {}
    
    for name, model in models.items():
        pipe = build_pipeline(model, num_cols, cat_cols, ord_dict)
        
        # 5-Fold Cross Validation trên log1p(y_train)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_r2, cv_rmsle = [], []
        for tr_i, val_i in kf.split(X_train):
            pipe.fit(X_train.iloc[tr_i], np.log1p(y_train.iloc[tr_i]))
            val_pred = np.expm1(pipe.predict(X_train.iloc[val_i]))
            m = calculate_metrics(y_train.iloc[val_i], val_pred)
            cv_r2.append(m["R2"])
            cv_rmsle.append(m["RMSLE"])
            
        # Huấn luyện trên toàn bộ Train và suy luận trên Test
        pipe.fit(X_train, np.log1p(y_train))
        y_pred = np.expm1(pipe.predict(X_test))
        
        metric = calculate_metrics(y_test, y_pred, model_name=name, dataset_name=dataset_name)
        metric["CV R2"] = round(float(np.mean(cv_r2)), 4)
        metric["CV RMSLE"] = round(float(np.mean(cv_rmsle)), 4)
        
        reg_step = pipe.named_steps["regressor"]
        metric["Best Alpha"] = round(float(reg_step.alpha_), 5) if hasattr(reg_step, "alpha_") else "N/A"
        
        results.append(metric)
        saved_models[name] = (pipe, y_pred)
        
    return pd.DataFrame(results), saved_models

res_d1, pipes_d1 = run_experiment(d1_train, d1_test, NUM_1, CAT_1, ORD_1, TARGET_1, "King County (USD)")
res_d2, pipes_d2 = run_experiment(d2_train, d2_test, NUM_2, CAT_2, ORD_2, TARGET_2, "Indian Urban (Lakhs)")

summary_df = pd.concat([res_d1, res_d2], ignore_index=True)
print_metrics_table(summary_df, title="BẢNG ĐỐI SÁNH HIỆU NĂNG MÔ HÌNH TUYẾN TÍNH BASELINE")
display(summary_df)"""))

# Cell 6: Phân tích Lasso Feature Selection
cells.append(nbf.v4.new_markdown_cell(r"""## 3. Khả năng chọn lọc đặc trưng của Lasso (Feature Selection)"""))

cells.append(nbf.v4.new_code_cell(r"""lasso_pipe = pipes_d1["Lasso Regression (L1)"][0]
features_out = lasso_pipe.named_steps["preprocessor"].get_feature_names_out()
coefs = lasso_pipe.named_steps["regressor"].coef_

coef_df = pd.DataFrame({"Feature": features_out, "Coef": coefs})
zero_coefs = coef_df[coef_df["Coef"] == 0]

print(f"Tổng số đặc trưng: {len(coef_df)} | Giữ lại: {len(coef_df) - len(zero_coefs)} | Triệt tiêu về 0: {len(zero_coefs)}")
print("Danh sách đặc trưng bị triệt tiêu:", zero_coefs["Feature"].tolist())

# Vẽ đồ thị Top 15 đặc trưng có trọng số lớn nhất
top_coefs = pd.concat([
    coef_df.sort_values(by="Coef", ascending=False).head(10),
    coef_df.sort_values(by="Coef", ascending=True).head(5)
]).sort_values(by="Coef")

plt.figure(figsize=(10, 5))
colors = ["crimson" if c < 0 else "forestgreen" for c in top_coefs["Coef"]]
plt.barh(top_coefs["Feature"], top_coefs["Coef"], color=colors)
plt.axvline(0, color="black", linestyle="--", alpha=0.7)
plt.title("King County: Top trọng số quan trọng nhất của mô hình Lasso")
plt.xlabel("Trọng số hồi quy (Log-scale)")
plt.tight_layout()
plt.show()"""))

# Cell 7: Chẩn đoán Phần dư (Residuals & Actual vs Predicted)
cells.append(nbf.v4.new_markdown_cell(r"""## 4. Chẩn đoán Sai số (Actual vs Predicted & Residual Plots)"""))

cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. King County: Actual vs Predicted
y_1 = d1_test[TARGET_1]
pred_1 = pipes_d1["Ridge Regression (L2)"][1]
res_1 = y_1 - pred_1
axes[0, 0].scatter(y_1 / 1e3, pred_1 / 1e3, alpha=0.3, color="royalblue", s=15)
max_1 = max(y_1.max(), pred_1.max()) / 1e3
axes[0, 0].plot([0, max_1], [0, max_1], "r--", lw=2)
axes[0, 0].set_title("King County: Actual vs Predicted ($k USD)")
axes[0, 0].set_xlabel("Giá thực tế ($k)")
axes[0, 0].set_ylabel("Giá dự đoán ($k)")

# 2. King County: Residual Plot
axes[0, 1].scatter(pred_1 / 1e3, res_1 / 1e3, alpha=0.3, color="teal", s=15)
axes[0, 1].axhline(0, color="red", linestyle="--", lw=2)
axes[0, 1].set_title("King County: Phân phối phần dư (Residuals)")
axes[0, 1].set_xlabel("Giá dự đoán ($k)")
axes[0, 1].set_ylabel("Phần dư ($k)")

# 3. Indian Urban: Actual vs Predicted
y_2 = d2_test[TARGET_2]
pred_2 = pipes_d2["Ridge Regression (L2)"][1]
res_2 = y_2 - pred_2
axes[1, 0].scatter(y_2, pred_2, alpha=0.3, color="coral", s=15)
max_2 = max(y_2.max(), pred_2.max())
axes[1, 0].plot([0, max_2], [0, max_2], "r--", lw=2)
axes[1, 0].set_title("Indian Urban: Actual vs Predicted (Lakhs INR)")
axes[1, 0].set_xlabel("Giá thực tế (Lakhs)")
axes[1, 0].set_ylabel("Giá dự đoán (Lakhs)")

# 4. Indian Urban: Residual Plot
axes[1, 1].scatter(pred_2, res_2, alpha=0.3, color="purple", s=15)
axes[1, 1].axhline(0, color="red", linestyle="--", lw=2)
axes[1, 1].set_title("Indian Urban: Phân phối phần dư (Residuals)")
axes[1, 1].set_xlabel("Giá dự đoán (Lakhs)")
axes[1, 1].set_ylabel("Phần dư (Lakhs)")

plt.tight_layout()
plt.show()"""))

nb.cells = cells

# Thực thi notebook và ghi file
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

print(">>> Đang chạy thực thi notebook chạy model...")
client = NotebookClient(nb, timeout=600, kernel_name="python3")
client.execute()

with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"✓ Đã lưu notebook chạy model thành công tại: {NOTEBOOK_PATH} ({os.path.getsize(NOTEBOOK_PATH):,} bytes)")
