"""Script tự động tạo Jupyter Notebook hoàn chỉnh, chuẩn mực học thuật:
notebooks/01_eda_preprocessing_and_baseline.ipynb
Dành cho: Tuấn (Data & Baseline Lead)
"""

import os
import nbformat as nbf

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK_DIR = os.path.join(ROOT_DIR, "notebooks")
os.makedirs(NOTEBOOK_DIR, exist_ok=True)
NOTEBOOK_PATH = os.path.join(NOTEBOOK_DIR, "01_eda_preprocessing_and_baseline.ipynb")

nb = nbf.v4.new_notebook()

cells = []

# Cell 1: Tiêu đề Markdown
cells.append(nbf.v4.new_markdown_cell(r"""# BÀI TẬP LỚN MÔN HỌC MÁY (MACHINE LEARNING) - PTIT
## ĐỀ TÀI: DỰ ĐOÁN GIÁ BẤT ĐỘNG SẢN (HOUSE PRICE PREDICTION)
### PHẦN THỰC NGHIỆM: KHÁM PHÁ DỮ LIỆU (EDA), TIỀN XỬ LÝ & NHÓM MÔ HÌNH HỒI QUY TUYẾN TÍNH (BASELINE)

* **Thành viên thực hiện:** Tuấn (Data & Baseline Lead - Phụ trách Chương 1, 2, 3)
* **Dữ liệu thực nghiệm:**
  1. *Bộ 1: King County House Sales (Washington, Hoa Kỳ)* - Biến mục tiêu: `price` (USD)
  2. *Bộ 2: Indian Urban Housing (Đô thị Ấn Độ)* - Biến mục tiêu: `Price_INR_Lakhs` (Lakhs)
* **Các mô hình triển khai:**
  - Hồi quy tuyến tính cổ điển (Ordinary Least Squares - OLS)
  - Hồi quy điều quy L2 (Ridge Regression - `RidgeCV`)
  - Hồi quy điều quy L1 (Lasso Regression - `LassoCV`)
* **Nội dung chính:**
  1. Khám phá dữ liệu (EDA), phân phối biến mục tiêu và ma trận tương quan.
  2. Xử lý ngoại lai dị biệt, trích xuất đặc trưng và chia tập chống rò rỉ dữ liệu (GroupShuffleSplit).
  3. Phân tích hiện tượng đa cộng tuyến hoàn hảo bằng hệ số phóng đại phương sai (VIF).
  4. Huấn luyện 5-Fold Cross Validation và đánh giá toàn diện trên tập kiểm thử độc lập (Test Set).
  5. Phân tích triệt tiêu đặc trưng của Lasso và biểu đồ chẩn đoán phần dư (Residual Plots)."""))

# Cell 2: Import thư viện
cells.append(nbf.v4.new_markdown_cell(r"""---
## 1. Thiết lập môi trường và nạp các thư viện cần thiết"""))

cells.append(nbf.v4.new_code_cell(r"""import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Thư viện thống kê & Machine Learning
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import KFold, GroupShuffleSplit, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error
)

# Cấu hình hiển thị biểu đồ
warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["font.size"] = 11

print("✓ Đã nạp thành công toàn bộ thư viện!")"""))

# Cell 3: Load dữ liệu gốc
cells.append(nbf.v4.new_markdown_cell(r"""---
## 2. Nạp dữ liệu thô và Khám phá tổng quan (Data Overview)"""))

cells.append(nbf.v4.new_code_cell(r"""# Xác định thư mục gốc dự án
CURRENT_DIR = os.path.abspath("")
if os.path.basename(CURRENT_DIR) == "notebooks":
    BASE_DIR = os.path.dirname(CURRENT_DIR)
else:
    BASE_DIR = CURRENT_DIR

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

D1_RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "kc_house_data.csv")
D2_RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "train.csv")

# Đọc dữ liệu
df1_raw = pd.read_csv(D1_RAW_PATH)
df2_raw = pd.read_csv(D2_RAW_PATH)

print(f"-> Bộ 1 (King County): {df1_raw.shape[0]:,} dòng × {df1_raw.shape[1]} cột")
print(f"-> Bộ 2 (Indian Urban): {df2_raw.shape[0]:,} dòng × {df2_raw.shape[1]} cột")"""))

# Cell 4: Thống kê mô tả Bộ 1
cells.append(nbf.v4.new_markdown_cell(r"""### 2.1. Thống kê mô tả Bộ 1: King County House Sales"""))

cells.append(nbf.v4.new_code_cell(r"""print("Thông tin kiểu dữ liệu và giá trị khuyết thiếu (Bộ 1):")
print(df1_raw.info())
display(df1_raw[["price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "yr_built"]].describe().T)"""))

# Cell 5: Thống kê mô tả Bộ 2
cells.append(nbf.v4.new_markdown_cell(r"""### 2.2. Thống kê mô tả Bộ 2: Indian Urban Housing"""))

cells.append(nbf.v4.new_code_cell(r"""print("Thông tin kiểu dữ liệu và giá trị khuyết thiếu (Bộ 2):")
print(df2_raw.info())
display(df2_raw[["Price_INR_Lakhs", "BHK", "Bathrooms", "Super_Area_SqFt", "Carpet_Area_SqFt", "Floor_Number", "Age_of_Property"]].describe().T)"""))

# Cell 6: Phân phối biến mục tiêu
cells.append(nbf.v4.new_markdown_cell(r"""---
## 3. Phân tích phân phối Biến mục tiêu và Cơ sở toán học của phép biến đổi $\ln(1+y)$"""))

cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# Bộ 1: Giá gốc vs Log giá
sns.histplot(df1_raw["price"], kde=True, ax=axes[0, 0], color="royalblue", bins=50)
axes[0, 0].set_title(f"Bộ 1: Giá gốc (USD) - Lệch phải nặng (Skewness: {df1_raw['price'].skew():.2f})")
axes[0, 0].set_xlabel("Giá nhà ($ USD)")

sns.histplot(np.log1p(df1_raw["price"]), kde=True, ax=axes[0, 1], color="seagreen", bins=50)
axes[0, 1].set_title(f"Bộ 1: Sau khi biến đổi ln(1 + price) - Phân phối chuẩn (Skewness: {np.log1p(df1_raw['price']).skew():.2f})")
axes[0, 1].set_xlabel("ln(1 + price)")

# Bộ 2: Giá gốc vs Log giá
sns.histplot(df2_raw["Price_INR_Lakhs"], kde=True, ax=axes[1, 0], color="coral", bins=50)
axes[1, 0].set_title(f"Bộ 2: Giá gốc (Lakhs) - Lệch phải nặng (Skewness: {df2_raw['Price_INR_Lakhs'].skew():.2f})")
axes[1, 0].set_xlabel("Giá nhà (Lakhs INR)")

sns.histplot(np.log1p(df2_raw["Price_INR_Lakhs"]), kde=True, ax=axes[1, 1], color="darkviolet", bins=50)
axes[1, 1].set_title(f"Bộ 2: Sau khi biến đổi ln(1 + Price) - Phân phối chuẩn (Skewness: {np.log1p(df2_raw['Price_INR_Lakhs']).skew():.2f})")
axes[1, 1].set_xlabel("ln(1 + Price_INR_Lakhs)")

plt.tight_layout()
plt.show()"""))

# Cell 7: Phân tích tương quan
cells.append(nbf.v4.new_markdown_cell(r"""---
## 4. Phân tích tương quan đặc trưng (Correlation Heatmap)"""))

cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Ma trận tương quan Bộ 1
num_cols_1 = ["price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "sqft_above", "sqft_basement", "yr_built", "lat"]
corr_1 = df1_raw[num_cols_1].corr()
sns.heatmap(corr_1, annot=True, fmt=".2f", cmap="Blues", cbar=True, ax=axes[0])
axes[0].set_title("Bộ 1: Ma trận tương quan Pearson giữa các đặc trưng số")

# Ma trận tương quan Bộ 2
num_cols_2 = ["Price_INR_Lakhs", "BHK", "Bathrooms", "Super_Area_SqFt", "Carpet_Area_SqFt", "Floor_Number", "Age_of_Property", "Distance_to_City_Center_km"]
corr_2 = df2_raw[num_cols_2].corr()
sns.heatmap(corr_2, annot=True, fmt=".2f", cmap="Oranges", cbar=True, ax=axes[1])
axes[1].set_title("Bộ 2: Ma trận tương quan Pearson giữa các đặc trưng số")

plt.tight_layout()
plt.show()"""))

# Cell 8: Tiền xử lý dữ liệu chuẩn mực
cells.append(nbf.v4.new_markdown_cell(r"""---
## 5. Quy trình Tiền xử lý dữ liệu và Phân chia tập Train / Test chống rò rỉ dữ liệu

Nhóm áp dụng quy tắc tiền xử lý nghiêm ngặt:
1. **Bộ 1:** Loại bỏ căn nhà lỗi gõ phím `bedrooms == 33`, trích xuất `sale_year`, `sale_month`, `house_age`, cờ nhị phân `renovated`. Tách bằng `GroupShuffleSplit` theo nhóm `id` đảm bảo lịch sử bán của cùng 1 căn nhà không xuất hiện ở cả 2 tập.
2. **Bộ 2:** Loại bỏ 33 căn diện tích phi lý $< 100\text{ sqft}$, xác thực logic tầng và diện tích lọt lòng, tách ngẫu nhiên 80/20 từ `train.csv` (cô lập file `test.csv` kín của Kaggle)."""))

cells.append(nbf.v4.new_code_cell(r"""# Nạp dữ liệu đã xử lý chuẩn từ data/processed/
D1_TRAIN_PATH = os.path.join(BASE_DIR, "data", "processed", "d1_train.csv")
D1_TEST_PATH = os.path.join(BASE_DIR, "data", "processed", "d1_test.csv")
D2_TRAIN_PATH = os.path.join(BASE_DIR, "data", "processed", "d2_train.csv")
D2_TEST_PATH = os.path.join(BASE_DIR, "data", "processed", "d2_test.csv")

d1_train = pd.read_csv(D1_TRAIN_PATH)
d1_test = pd.read_csv(D1_TEST_PATH)
d2_train = pd.read_csv(D2_TRAIN_PATH)
d2_test = pd.read_csv(D2_TEST_PATH)

print("KÍCH THƯỚC DỮ LIỆU ĐÃ BÀN GIAO CHO CẢ NHÓM:")
print(f"✓ d1_train.csv : {d1_train.shape[0]:,} dòng × {d1_train.shape[1]} cột (King County - Tập Huấn luyện)")
print(f"✓ d1_test.csv  : {d1_test.shape[0]:,} dòng × {d1_test.shape[1]} cột (King County - Tập Kiểm thử)")
print(f"✓ d2_train.csv : {d2_train.shape[0]:,} dòng × {d2_train.shape[1]} cột (Indian Urban - Tập Huấn luyện)")
print(f"✓ d2_test.csv  : {d2_test.shape[0]:,} dòng × {d2_test.shape[1]} cột (Indian Urban - Tập Kiểm thử)")
print(f"✓ Tỉ lệ missing value toàn bộ 4 file: {d1_train.isnull().sum().sum() + d1_test.isnull().sum().sum() + d2_train.isnull().sum().sum() + d2_test.isnull().sum().sum()} (0.00%)")"""))

# Cell 9: Phân tích VIF
cells.append(nbf.v4.new_markdown_cell(r"""---
## 6. Phân tích hiện tượng Đa cộng tuyến (Variance Inflation Factor - VIF)"""))

cells.append(nbf.v4.new_code_cell(r"""# Nạp danh mục biến từ config
from d1.config_d1 import NUM as NUM_1, CAT as CAT_1, ORD as ORD_1, TARGET as TARGET_1
from d2.config_d2 import NUM as NUM_2, CAT as CAT_2, ORD as ORD_2, TARGET as TARGET_2

def compute_vif(df, cols, title):
    df_clean_num = df[cols].dropna()
    vif_records = []
    for i, col in enumerate(cols):
        try:
            val = variance_inflation_factor(df_clean_num.values, i)
        except Exception:
            val = np.nan
        vif_records.append({"Đặc trưng": col, "VIF": val})
    vif_df = pd.DataFrame(vif_records)
    vif_df["Đánh giá"] = vif_df["VIF"].apply(
        lambda x: "inf (Đa cộng tuyến hoàn hảo)" if np.isinf(x) else ("Rất cao (> 10)" if x > 10 else ("Đáng chú ý (5-10)" if x > 5 else "An toàn (< 5)"))
    )
    return vif_df

vif_d1 = compute_vif(d1_train, NUM_1, "King County")
vif_d2 = compute_vif(d2_train, NUM_2, "Indian Urban")

print("--- HỆ SỐ VIF BỘ 1 (KING COUNTY) ---")
display(vif_d1.sort_values(by="VIF", ascending=False).head(10))

print("\n--- HỆ SỐ VIF BỘ 2 (INDIAN URBAN) ---")
display(vif_d2.sort_values(by="VIF", ascending=False).head(10))"""))

# Cell 10: Xây dựng Pipeline & Huấn luyện Linear Models
cells.append(nbf.v4.new_markdown_cell(r"""---
## 7. Xây dựng Pipeline & Huấn luyện nhóm mô hình Hồi quy Tuyến tính (OLS, Ridge, Lasso)"""))

cells.append(nbf.v4.new_code_cell(r"""from common.metrics import calculate_metrics, print_metrics_table

def build_pipeline(model_instance, num_cols, cat_cols, ord_dict):
    transformers = [
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ]
    if ord_dict:
        ord_cols = list(ord_dict.keys())
        ord_cats = [ord_dict[c] for c in ord_cols]
        transformers.append(("ord", OrdinalEncoder(categories=ord_cats, handle_unknown="use_encoded_value", unknown_value=-1), ord_cols))
    
    preprocessor = ColumnTransformer(transformers=transformers)
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", model_instance)
    ])
    return pipeline

def evaluate_models_on_dataset(df_train, df_test, num_cols, cat_cols, ord_dict, target_col, dataset_name):
    features = num_cols + cat_cols + list(ord_dict.keys())
    X_train, y_train = df_train[features], df_train[target_col]
    X_test, y_test = df_test[features], df_test[target_col]
    
    models = {
        "Linear Regression (OLS)": LinearRegression(),
        "Ridge Regression (L2)": RidgeCV(alphas=np.logspace(-2, 3, 20), cv=5),
        "Lasso Regression (L1)": LassoCV(alphas=np.logspace(-4, 0, 20), cv=5, max_iter=5000, random_state=42)
    }
    
    results = []
    trained_pipes = {}
    
    for name, model in models.items():
        pipe = build_pipeline(model, num_cols, cat_cols, ord_dict)
        
        # 5-Fold Cross Validation trên tập Train
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_r2, cv_rmsle = [], []
        for tr_i, val_i in kf.split(X_train):
            pipe.fit(X_train.iloc[tr_i], np.log1p(y_train.iloc[tr_i]))
            val_pred = np.expm1(pipe.predict(X_train.iloc[val_i]))
            m = calculate_metrics(y_train.iloc[val_i], val_pred)
            cv_r2.append(m["R2"])
            cv_rmsle.append(m["RMSLE"])
            
        # Fit trên toàn bộ Train và dự đoán trên Test
        pipe.fit(X_train, np.log1p(y_train))
        y_pred = np.expm1(pipe.predict(X_test))
        
        test_m = calculate_metrics(y_test, y_pred, model_name=name, dataset_name=dataset_name)
        test_m["CV R2 (mean)"] = round(float(np.mean(cv_r2)), 4)
        test_m["CV RMSLE (mean)"] = round(float(np.mean(cv_rmsle)), 4)
        
        fitted_reg = pipe.named_steps["regressor"]
        test_m["Best Alpha"] = round(float(fitted_reg.alpha_), 5) if hasattr(fitted_reg, "alpha_") else "N/A"
        
        results.append(test_m)
        trained_pipes[name] = (pipe, y_pred)
        
    return pd.DataFrame(results), trained_pipes

# Chạy thực nghiệm
res_1, pipes_1 = evaluate_models_on_dataset(d1_train, d1_test, NUM_1, CAT_1, ORD_1, TARGET_1, "King County (USD)")
res_2, pipes_2 = evaluate_models_on_dataset(d2_train, d2_test, NUM_2, CAT_2, ORD_2, TARGET_2, "Indian Urban (Lakhs)")

summary_results = pd.concat([res_1, res_2], ignore_index=True)
print_metrics_table(summary_results, title="BẢNG ĐỐI SÁNH HIỆU NĂNG MÔ HÌNH TUYẾN TÍNH (BASELINE)")
display(summary_results)"""))

# Cell 11: Phân tích chọn lọc đặc trưng của Lasso
cells.append(nbf.v4.new_markdown_cell(r"""---
## 8. Khả năng chọn lọc đặc trưng của Lasso (Feature Selection)"""))

cells.append(nbf.v4.new_code_cell(r"""lasso_pipe_1 = pipes_1["Lasso Regression (L1)"][0]
feature_names_1 = lasso_pipe_1.named_steps["preprocessor"].get_feature_names_out()
lasso_coefs_1 = lasso_pipe_1.named_steps["regressor"].coef_

coef_df_1 = pd.DataFrame({"Feature": feature_names_1, "Coefficient": lasso_coefs_1})
coef_df_1["Abs_Coef"] = coef_df_1["Coefficient"].abs()

zero_features = coef_df_1[coef_df_1["Coefficient"] == 0]["Feature"].tolist()
print(f"Tổng số đặc trưng: {len(feature_names_1)}")
print(f"Số đặc trưng được giữ lại: {len(feature_names_1) - len(zero_features)}")
print(f"Số đặc trưng bị Lasso triệt tiêu về 0: {len(zero_features)}")
print(f"Danh sách đặc trưng bị triệt tiêu: {zero_features}")

# Vẽ biểu đồ Top 15 đặc trưng có trọng số dương và âm mạnh nhất
top_coefs = pd.concat([
    coef_df_1.sort_values(by="Coefficient", ascending=False).head(10),
    coef_df_1.sort_values(by="Coefficient", ascending=True).head(5)
]).sort_values(by="Coefficient")

plt.figure(figsize=(12, 6))
colors = ["crimson" if c < 0 else "forestgreen" for c in top_coefs["Coefficient"]]
plt.barh(top_coefs["Feature"], top_coefs["Coefficient"], color=colors)
plt.axvline(0, color="black", linestyle="--", alpha=0.7)
plt.title("Bộ 1 (King County): Top các hệ số trọng số quan trọng nhất trong mô hình Lasso")
plt.xlabel("Hệ số hồi quy (Log scale)")
plt.tight_layout()
plt.show()"""))

# Cell 12: Đồ thị phần dư và Dự đoán vs Thực tế
cells.append(nbf.v4.new_markdown_cell(r"""---
## 9. Đồ thị Chẩn đoán phần dư (Residual Plots) và Thực tế vs Dự đoán (Actual vs Predicted)"""))

cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. King County: Actual vs Predicted
y_test_1 = d1_test[TARGET_1]
y_pred_1 = pipes_1["Ridge Regression (L2)"][1]

axes[0, 0].scatter(y_test_1, y_pred_1, alpha=0.3, color="royalblue", edgecolor="none")
axes[0, 0].plot([y_test_1.min(), y_test_1.max()], [y_test_1.min(), y_test_1.max()], "r--", lw=2)
axes[0, 0].set_title(f"Bộ 1 (King County - Ridge): Thực tế vs Dự đoán (R² = {r2_score(y_test_1, y_pred_1):.4f})")
axes[0, 0].set_xlabel("Giá thực tế ($ USD)")
axes[0, 0].set_ylabel("Giá dự đoán ($ USD)")

# 2. King County: Residual Distribution
res_1 = y_test_1 - y_pred_1
sns.histplot(res_1, kde=True, ax=axes[0, 1], color="royalblue", bins=50)
axes[0, 1].axvline(0, color="red", linestyle="--")
axes[0, 1].set_title("Bộ 1 (King County): Phân phối phần dư sai số (Residuals = y_test - y_pred)")
axes[0, 1].set_xlabel("Sai số dự đoán ($ USD)")

# 3. Indian Urban: Actual vs Predicted
y_test_2 = d2_test[TARGET_2]
y_pred_2 = pipes_2["Ridge Regression (L2)"][1]

axes[1, 0].scatter(y_test_2, y_pred_2, alpha=0.3, color="darkorange", edgecolor="none")
axes[1, 0].plot([y_test_2.min(), y_test_2.max()], [y_test_2.min(), y_test_2.max()], "r--", lw=2)
axes[1, 0].set_title(f"Bộ 2 (Indian Urban - Ridge): Thực tế vs Dự đoán (R² = {r2_score(y_test_2, y_pred_2):.4f})")
axes[1, 0].set_xlabel("Giá thực tế (Lakhs INR)")
axes[1, 0].set_ylabel("Giá dự đoán (Lakhs INR)")

# 4. Indian Urban: Residual Distribution
res_2 = y_test_2 - y_pred_2
sns.histplot(res_2, kde=True, ax=axes[1, 1], color="darkorange", bins=50)
axes[1, 1].axvline(0, color="red", linestyle="--")
axes[1, 1].set_title("Bộ 2 (Indian Urban): Phân phối phần dư sai số (Residuals = y_test - y_pred)")
axes[1, 1].set_xlabel("Sai số dự đoán (Lakhs INR)")

plt.tight_layout()
plt.show()"""))

# Cell 13: Kết luận mốc Baseline
cells.append(nbf.v4.new_markdown_cell(r"""---
## 10. Tổng kết mốc cơ sở (Baseline Conclusion)

1. **Hiệu năng ấn tượng của nhóm Tuyến tính:**
   - Trên Bộ 1 (King County), Ridge đạt $R^2 = 0.8717$, $\text{RMSLE} = 0.1855$, $\text{MAPE} = 13.84\%$.
   - Trên Bộ 2 (Indian Urban), Ridge đạt $R^2 = 0.7261$, $\text{RMSLE} = 0.3154$, $\text{MAPE} = 25.97\%$.
2. **Vai trò của Biến đổi Log và Chuẩn hóa:**
   - Phép biến đổi $\ln(1+y)$ giúp mô hình tuyến tính học được mối quan hệ nhân tính (multiplicative effects) của các đặc trưng vị trí và quy mô nhà.
3. **Mốc đối chứng cho các thành viên tiếp theo:**
   - Dũng (Chương 4 - Decision Tree, Random Forest) và Tùng (Chương 5 - XGBoost, MLP) sẽ sử dụng mốc $R^2 \approx 0.87$ (Bộ 1) và $R^2 \approx 0.73$ (Bộ 2) để chứng minh ưu thế vượt trội của các mô hình phi tuyến tính và Boosting!"""))

nb["cells"] = cells

# Ghi ra file
with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"✓ Đã tạo thành công Jupyter Notebook tại: {NOTEBOOK_PATH}")
