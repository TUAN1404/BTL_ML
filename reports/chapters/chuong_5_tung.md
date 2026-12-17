# NỘI DUNG BÁO CÁO BÀI TẬP LỚN: CHƯƠNG 5
**Đề tài:** Dự đoán giá bất động sản (House Price Prediction)  
**Môn học:** Học máy (Machine Learning) - Học viện Công nghệ Bưu chính Viễn thông (PTIT)  
**Thành viên phụ trách:** Tùng (Advanced Models & Pipeline Lead)

---

# CHƯƠNG 5: NHÓM MÔ HÌNH NÂNG CAO (NEURAL NETWORK & GRADIENT BOOSTING) VÀ PIPELINE DÙNG CHUNG

Chương 3 đã thiết lập mốc cơ sở tuyến tính (OLS, Ridge, Lasso). Trên King County (d1), mốc này đạt R2 test 0.8717 và RMSLE 0.1855. Trên Indian Urban (d2), mốc đạt R2 test 0.7263 và RMSLE 0.3154. Chương 4 đưa Random Forest đã tinh chỉnh lên R2 test 0.8766 (d1, RMSLE 0.1779) và 0.7563 (d2, RMSLE 0.2984). Chương 5 tiếp tục theo hướng đó với ba mô hình nâng cao: mạng nơ-ron MLPRegressor, XGBoost và LightGBM.

Hai bộ dữ liệu có quy mô khác nhau. d1 (King County, giá tính bằng USD) có 17.291 mẫu train và 4.321 mẫu test, gồm 20 biến số và 1 biến phân loại `zipcode`, biến mục tiêu là `price`. d2 (Indian Urban, giá tính bằng Lakhs) có 63.973 mẫu train và 15.994 mẫu test, gồm 12 biến số, 2 biến phân loại `City`, `Property_Type` và 2 biến thứ bậc `Locality_Type`, `Furnishing_Status`, biến mục tiêu là `Price_INR_Lakhs`.

Mọi con số trong chương đều được đo trực tiếp từ các tệp sau: `results/summary_comparison.csv`, `results/neural_boost_results.csv`, `results/neural_boost_experiments_summary.json`, `results/neural_boost_feature_importances.csv`, `results/d1_segment_errors.csv`, `results/d2_segment_errors.csv`, `results/d1_top5_errors.csv`, `results/d2_top5_errors.csv` và `models/best_models_metadata.json`. Không có số liệu nào được ước lượng thêm.

---

## 5.1 Kiến trúc Pipeline dùng chung và Quy trình Đánh giá Không rò rỉ dữ liệu

Toàn bộ mô hình nâng cao được xây dựng trên cùng một pipeline trong `common/pipeline.py`, nhằm bảo đảm các mô hình được so sánh công bằng.

### 5.1.1 ColumnTransformer qua `build_preprocessor`

Hàm `build_preprocessor(num_cols, cat_cols, ord_dict, scale_num)` tạo một `ColumnTransformer` với ba nhánh:

* **Biến số:** `SimpleImputer(strategy="median")` điền giá trị thiếu bằng trung vị. Khi `scale_num=True` (dùng cho MLP), biến số được nối thêm `StandardScaler()` để đưa về trung bình 0 và độ lệch chuẩn 1. Khi `scale_num=False` (dùng cho cây boosting), chỉ giữ bước điền trung vị vì cây không nhạy với thang đo.
* **Biến phân loại:** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`. Giá trị chưa từng thấy trong tập train được mã hóa thành vector toàn 0 thay vì gây lỗi.
* **Biến thứ bậc:** `OrdinalEncoder(categories=..., handle_unknown="use_encoded_value", unknown_value=-1)`. Thứ tự các mức được cố định theo `ord_dict`, còn giá trị lạ được gán về -1.

### 5.1.2 Biến đổi mục tiêu bằng `TransformedTargetRegressor`

Hàm `build_log_target_pipeline` bọc `Pipeline(preprocessor, regressor)` trong `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`. Mô hình học trên $z = \ln(1+y)$, sau đó dự đoán được đưa về thang gốc bằng $\hat{y} = \exp(\hat{z}) - 1$. Cơ chế này có hai tác dụng: phân phối giá nhà lệch phải được làm mượt hơn, và việc `expm1` chỉ được áp dụng đúng một lần. Đây là điều kiện để `app.py` dự đoán trực tiếp trên thang gốc.

```mermaid
flowchart LR
    A["Dữ liệu đã làm sạch"] --> B["ColumnTransformer (impute, scale, encode)"]
    B --> C["Mô hình hồi quy (MLP, XGBoost, LightGBM)"]
    C --> D["Dự đoán trên log1p(y)"]
    D --> E["expm1 đưa về thang gốc"]
    E --> F["Chỉ số trên tập test"]
```

### 5.1.3 Đánh giá 5-Fold Cross-Validation không rò rỉ

Hàm `get_kfold_cv(n_splits=5, random_state=42)` tạo `KFold` có xáo trộn với hạt giống cố định, nên kết quả tái lập được. Hàm `evaluate_5fold_cv_log_target` tạo một pipeline mới cho mỗi fold. Bộ chuẩn hóa, bộ mã hóa và mô hình đều được fit lại chỉ trên phần train của fold đó, sau đó đo trên phần validation. Nhờ vậy thông tin từ tập kiểm định không đi vào quá trình huấn luyện.

Quá trình tinh chỉnh siêu tham số dùng `RandomizedSearchCV` với 5-Fold CV và thang điểm `neg_root_mean_squared_error` trên biến log. Tập test không được dùng trong bước này.

### 5.1.4 Các chỉ số đánh giá

Với $y_i$ là giá thật, $\hat{y}_i$ là giá dự đoán và $\bar{y}$ là trung bình giá thật, các chỉ số được tính như sau:

$$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}$$

$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}, \quad \text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

$$\text{MAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \left| \frac{y_i - \hat{y}_i}{y_i} \right|$$

$$\text{RMSLE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left( \ln(1+y_i) - \ln(1+\hat{y}_i) \right)^2}$$

RMSLE là RMSE tính trên thang $\ln(1+y)$. Với phân phối giá nhà lệch phải, RMSLE không bị các căn biệt thự rất đắt chi phối như RMSE, nên được dùng làm tiêu chí xếp hạng chính. R2, RMSE, MAE và MAPE vẫn được báo cáo trên thang gốc để dễ diễn giải.

---

## 5.2 Mạng nơ-ron đa tầng (MLPRegressor)

### 5.2.1 Cơ sở toán học

Mạng nơ-ron truyền thẳng có $L$ tầng ẩn. Với đầu vào $x$ đã chuẩn hóa, tầng ẩn thứ $l$ được tính như sau:

$$h^{(0)} = x, \quad h^{(l)} = \text{ReLU}\left(W^{(l)} h^{(l-1)} + b^{(l)}\right), \quad \hat{z} = w_{\text{out}}^{T} h^{(L)} + b_{\text{out}}$$

Hàm mất mát là MSE có điều chuẩn L2 trên biến $z = \ln(1+y)$:

$$\mathcal{L} = \frac{1}{2n} \sum_{i=1}^{n} (z_i - \hat{z}_i)^2 + \frac{\alpha}{2} \sum_{l} \lVert W^{(l)} \rVert_2^2$$

Trong đó $\alpha$ là hệ số điều chuẩn. Mô hình được tối ưu bằng Adam. Việc chuẩn hóa `StandardScaler` là bắt buộc với MLP, vì gradient descent rất nhạy với thang đo. Nếu không chuẩn hóa, các biến có giá trị lớn như `sqft_living` hoặc `Super_Area_SqFt` sẽ làm gradient mất cân bằng và việc hội tụ chậm hoặc không ổn định.

### 5.2.2 Không gian tìm kiếm và cấu hình tốt nhất

Không gian tìm kiếm gồm 6 tổ hợp ngẫu nhiên (`mlp_n_iter=6`) được đánh giá bằng 5-Fold CV:

| Siêu tham số | Không gian tìm kiếm |
|---|---|
| `hidden_layer_sizes` | (64, 32), (128, 64), (128, 64, 32), (256, 128) |
| `alpha` | 1e-4, 1e-3, 1e-2, 1e-1 |
| `learning_rate_init` | 5e-4, 1e-3, 3e-3, 5e-3 |
| `batch_size` | Thích nghi theo số dòng train (hàm `_batch_sizes`) |

Cố định trong mọi cấu hình: `activation="relu"`, `solver="adam"`, `early_stopping=True`, `validation_fraction=0.1`, `n_iter_no_change=15`, `max_iter=300`, `random_state=42`.

Cấu hình tốt nhất trên cả hai bộ dữ liệu là `hidden_layer_sizes = (64, 32)`, `alpha = 0.1`, `batch_size = 256`, `learning_rate_init = 0.001`.

### 5.2.3 Thời gian và sự hội tụ đo được

| Bộ dữ liệu | Thời gian tinh chỉnh (s) | Thời gian fit cuối (s) | Số epoch chạy | Loss cuối | Loss tốt nhất | Val R2 tốt nhất (log1p) | Epoch tốt nhất |
|---|---|---|---|---|---|---|---|
| d1 (King County) | 82.74 | 21.55 | 157 | 0.020572 | 0.020572 | 0.888903 | 141 |
| d2 (Indian Urban) | 105.90 | 27.66 | 65 | 0.044129 | 0.044112 | 0.885068 | 49 |

Lưu ý: `best_val_r2` được tính trong không gian log1p bên trong `MLPRegressor`, còn R2 test và R2 CV được tính trên thang giá gốc (USD hoặc Lakhs). Vì vậy `best_val_r2` (0.8851 trên d2) cao hơn R2 test gốc (0.7635). Hai thang đo không so sánh trực tiếp được.

Đường cong loss và R2 validation theo epoch:

![Đường cong loss MLP trên d1](../../results/figures/d1_mlp_loss_curve.png)

![Đường cong loss MLP trên d2](../../results/figures/d2_mlp_loss_curve.png)

Trên d1, mạng dừng sau 157 epoch và chọn trọng số tốt nhất tại epoch 141. Trên d2, mạng dừng sớm hơn sau 65 epoch, với epoch tốt nhất là 49. Early stopping hoạt động đúng trong cả hai trường hợp.

### 5.2.4 Kết quả và độ ổn định

| Bộ dữ liệu | Train R2 | CV R2 (mean ± std) | CV RMSLE (mean ± std) | Test R2 | Test RMSE | Test RMSLE | Test MAE | Test MAPE (%) |
|---|---|---|---|---|---|---|---|---|
| d1 | 0.8989 | 0.7667 ± 0.0923 | 0.1881 ± 0.0043 | 0.8835 | 127148.67 | 0.1806 | 71851.96 | 13.39 |
| d2 | 0.7951 | 0.7911 ± 0.0146 | 0.2932 ± 0.0037 | 0.7635 | 73.08 | 0.2933 | 32.66 | 23.74 |

MLP là mô hình có R2 test cao nhất trên d2 (0.7635), và có RMSE thấp nhất (73.08 Lakhs). Trên d1, MLP đứng sau XGBoost và LightGBM.

Độ biến động CV của d1 cao (R2 std 0.0923) trong khi RMSLE std lại nhỏ (0.0043). Lý do là RMSLE đo trên thang log, còn R2 đo trên thang USD. Một vài căn biệt thự rất đắt, nếu dự đoán lệch, sẽ làm sai số bình phương trên thang USD tăng mạnh, nên R2 của một số fold giảm nhiều.

Khi thử nghiệm nhanh với mẫu 240 dòng, MLP cho R2 âm rất lớn và phương sai CV rất cao. Đây là hiện tượng bất ổn do dữ liệu quá ít, không phải lỗi mã nguồn. Trên toàn bộ tập train của d1, cùng cấu hình cho R2 test 0.8755. Vì vậy các bài kiểm thử đơn vị dùng mẫu 1.000 dòng để đủ ổn định.

---

## 5.3 Nhóm mô hình Gradient Boosting trên cây (XGBoost và LightGBM)

### 5.3.1 Cơ sở toán học

Boosting xây dựng tập hợp cây theo kiểu cộng dồn. Ở vòng $t$, mô hình được cập nhật như sau:

$$\hat{z}_i^{(t)} = \hat{z}_i^{(t-1)} + \eta \, f_t(x_i)$$

Trong đó $\eta$ là tốc độ học và $f_t$ là cây thứ $t$. Hàm mục tiêu có thêm số hạng điều chuẩn cho độ phức tạp của cây:

$$\mathcal{L}^{(t)} = \sum_{i=1}^{n} l\left(z_i, \hat{z}_i^{(t-1)} + f_t(x_i)\right) + \Omega(f_t), \quad \Omega(f) = \gamma T + \frac{1}{2} \lambda \sum_{j=1}^{T} w_j^2 + \alpha \sum_{j=1}^{T} |w_j|$$

Trong đó $T$ là số lá, $w_j$ là giá trị tại lá thứ $j$, $\lambda$ là hệ số L2 (`reg_lambda`) và $\alpha$ là hệ số L1 (`reg_alpha`). XGBoost khai triển Taylor bậc hai với $g_i$ và $h_i$ là đạo hàm bậc một và bậc hai của hàm mất mát. Giá trị tối ưu tại lá $j$ và độ lợi khi tách nút được tính như sau:

$$w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}, \quad \text{Gain} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma$$

### 5.3.2 So sánh XGBoost và LightGBM

| Tiêu chí | XGBoost | LightGBM |
|---|---|---|
| Cách mọc cây | Theo độ sâu (depth-wise), kiểm soát bằng `max_depth` | Theo lá (leaf-wise), kiểm soát bằng `num_leaves` |
| Cách tìm điểm tách | Histogram (`tree_method="hist"`) | Histogram |
| Điều kiện tối thiểu của lá | `min_child_weight` | `min_child_samples` |
| Thời gian fit d1 (s) | 3.29 | 1.73 |
| Thời gian fit d2 (s) | 6.26 | 2.01 |

Leaf-wise của LightGBM luôn tách lá có độ lợi lớn nhất, nên cây có thể sâu và bất đối xứng, đổi lại tốc độ nhanh hơn. Depth-wise của XGBoost mọc đều theo từng tầng, ổn định hơn nhưng chậm hơn.

Trên Windows, LightGBM 4.7.0 gây lỗi truy cập bộ nhớ trong `set_label` khi dùng với DataFrame của pandas. Dự án ghim `lightgbm==4.6.0` trong `requirements.txt` để tránh lỗi này.

### 5.3.3 Tinh chỉnh siêu tham số và cấu hình tốt nhất

Cả hai mô hình được tinh chỉnh bằng `RandomizedSearchCV` với 12 tổ hợp (`boost_n_iter=12`) và 5-Fold CV. Không gian tìm kiếm của XGBoost gồm `n_estimators` trong {200, 400, 600, 800}, `max_depth` trong {4, 5, 6, 8}, `learning_rate` trong {0.03, 0.05, 0.08, 0.1}, `subsample` trong {0.7, 0.8, 0.9, 1.0}, `colsample_bytree` trong {0.6, 0.7, 0.8, 1.0}, `reg_alpha` trong {0.0, 0.1, 1.0}, `reg_lambda` trong {1.0, 2.0, 5.0} và `min_child_weight` trong {1, 3, 5, 10}. Không gian của LightGBM gồm `num_leaves` trong {15, 31, 63, 95}, `max_depth` trong {-1, 6, 8, 12}, `min_child_samples` trong {10, 20, 30, 50}, và các siêu tham số khác tương tự.

Cấu hình tốt nhất đo được:

| Bộ dữ liệu | Mô hình | Tham số chính |
|---|---|---|
| d1 | XGBoost | `max_depth = 5`, `learning_rate = 0.08`, `n_estimators = 800`, `reg_lambda = 2.0`, `reg_alpha = 0.1`, `colsample_bytree = 0.6`, `min_child_weight = 1`, `subsample = 1.0` |
| d1 | LightGBM | `num_leaves = 63`, `max_depth = 6`, `learning_rate = 0.05`, `n_estimators = 800`, `min_child_samples = 50`, `colsample_bytree = 0.8`, `subsample = 0.9`, `reg_lambda = 1.0`, `reg_alpha = 0.1` |
| d2 | XGBoost | `max_depth = 4`, `learning_rate = 0.05`, `n_estimators = 800`, `reg_lambda = 5.0`, `reg_alpha = 0.1`, `colsample_bytree = 0.6`, `subsample = 0.8`, `min_child_weight = 1` |
| d2 | LightGBM | `num_leaves = 15`, `max_depth = 12`, `learning_rate = 0.05`, `n_estimators = 400`, `min_child_samples = 50`, `colsample_bytree = 0.7`, `subsample = 0.9`, `reg_lambda = 5.0`, `reg_alpha = 0.1` |

Thời gian tinh chỉnh đo được: d1 XGBoost 19.39 s, d1 LightGBM 12.17 s, d2 XGBoost 41.34 s, d2 LightGBM 26.99 s.

### 5.3.4 Early stopping

Số vòng boosting tối ưu được xác định bằng early stopping trên một phần validation tách từ tập train:

| Bộ dữ liệu | Mô hình | Số vòng tối ưu (best iteration) | Val RMSLE tốt nhất |
|---|---|---|---|
| d1 | XGBoost | 475 / 800 | 0.156763 |
| d1 | LightGBM | 504 / 800 | 0.156653 |
| d2 | XGBoost | 437 / 800 | 0.295910 |
| d2 | LightGBM | 386 / 400 | 0.296001 |

Trên d1, cả hai mô hình dừng trước khi chạm trần 800 vòng, cho thấy số vòng 800 của cấu hình tốt nhất là vượt quá mức cần thiết. Trên d2 LightGBM, mô hình dùng gần hết trần 400 vòng.

### 5.3.5 Độ quan trọng đặc trưng

Độ quan trọng được tính theo gain và chuẩn hóa để tổng bằng 1. Bảng dưới đây là top 8 của từng mô hình:

**d1 - XGBoost** (Top-4 = 80.10%, Top-8 = 92.40%)

| Hạng | Đặc trưng | Tỷ trọng gain (%) |
|---|---|---|
| 1 | zipcode | 39.63 |
| 2 | grade | 21.54 |
| 3 | lat | 10.86 |
| 4 | sqft_living | 8.07 |
| 5 | waterfront | 4.84 |
| 6 | view | 4.07 |
| 7 | sqft_above | 1.90 |
| 8 | sqft_living15 | 1.48 |

**d1 - LightGBM** (Top-4 = 80.52%, Top-8 = 91.54%)

| Hạng | Đặc trưng | Tỷ trọng gain (%) |
|---|---|---|
| 1 | lat | 31.71 |
| 2 | sqft_living | 22.46 |
| 3 | grade | 22.24 |
| 4 | long | 4.11 |
| 5 | sqft_living15 | 3.80 |
| 6 | sqft_above | 3.73 |
| 7 | house_age | 1.78 |
| 8 | zipcode | 1.71 |

Khác biệt đáng chú ý: XGBoost gom gain của toàn bộ các cột one-hot `zipcode` lại, nên `zipcode` đứng đầu với 39.63%. LightGBM học vị trí chủ yếu qua biến liên tục `lat` (31.71%) và `long` (4.11%), nên `zipcode` chỉ còn 1.71%.

**d2 - XGBoost** (Top-4 = 97.91%, Top-8 = 99.60%)

| Hạng | Đặc trưng | Tỷ trọng gain (%) |
|---|---|---|
| 1 | City | 68.88 |
| 2 | Locality_Type | 13.85 |
| 3 | Super_Area_SqFt | 11.03 |
| 4 | Carpet_Area_SqFt | 4.15 |
| 5 | Age_of_Property | 0.93 |
| 6 | Distance_to_City_Center_km | 0.49 |
| 7 | Property_Type | 0.17 |
| 8 | Gated_Community | 0.09 |

**d2 - LightGBM** (Top-4 = 96.35%, Top-8 = 99.89%)

| Hạng | Đặc trưng | Tỷ trọng gain (%) |
|---|---|---|
| 1 | Super_Area_SqFt | 41.97 |
| 2 | City | 30.77 |
| 3 | Locality_Type | 13.74 |
| 4 | Carpet_Area_SqFt | 9.87 |
| 5 | Age_of_Property | 1.85 |
| 6 | Distance_to_City_Center_km | 1.59 |
| 7 | Distance_to_Metro_km | 0.06 |
| 8 | Total_Floors | 0.04 |

Trên d2, bốn đặc trưng đầu tiên chiếm gần như toàn bộ gain (96.35% đến 97.91%). Điều này cho thấy tín hiệu giá trên d2 tập trung ở vài biến thô về thành phố, khu vực và diện tích. Vì vậy khoảng cách giữa boosting và các mô hình khác trên d2 bị giới hạn.

Biểu đồ độ quan trọng đặc trưng:

![Độ quan trọng đặc trưng XGBoost trên d1](../../results/figures/d1_xgb_feature_importance.png)

![Độ quan trọng đặc trưng LightGBM trên d1](../../results/figures/d1_lgbm_feature_importance.png)

![Độ quan trọng đặc trưng XGBoost trên d2](../../results/figures/d2_xgb_feature_importance.png)

![Độ quan trọng đặc trưng LightGBM trên d2](../../results/figures/d2_lgbm_feature_importance.png)

---

## 5.4 Khả năng tổng quát hóa, chẩn đoán phần dư và sai số theo phân khúc giá

### 5.4.1 Train, CV và Test

| Bộ dữ liệu | Mô hình | Train R2 | CV R2 (mean ± std) | CV RMSLE (mean ± std) | Test R2 | Test RMSLE | Khoảng cách Train - Test R2 |
|---|---|---|---|---|---|---|---|
| d1 | XGBoost | 0.9723 | 0.8964 ± 0.0189 | 0.1584 ± 0.0034 | 0.9133 | 0.1599 | 0.0590 |
| d1 | LightGBM | 0.9481 | 0.8983 ± 0.0136 | 0.1586 ± 0.0036 | 0.9103 | 0.1605 | 0.0378 |
| d1 | MLP | 0.8989 | 0.7667 ± 0.0923 | 0.1881 ± 0.0043 | 0.8835 | 0.1806 | 0.0154 |
| d2 | XGBoost | 0.8087 | 0.7942 ± 0.0149 | 0.2912 ± 0.0036 | 0.7626 | 0.2928 | 0.0461 |
| d2 | LightGBM | 0.8024 | 0.7939 ± 0.0139 | 0.2913 ± 0.0037 | 0.7619 | 0.2927 | 0.0405 |
| d2 | MLP | 0.7951 | 0.7911 ± 0.0146 | 0.2932 ± 0.0037 | 0.7635 | 0.2933 | 0.0316 |

Trên d1, XGBoost và LightGBM có khoảng cách Train - Test R2 lớn hơn MLP. Điều này cho thấy cây boosting học tốt hơn trên tập train, và một phần chênh lệch đó là hiện tượng quá khớp nhẹ. Trên d2, khoảng cách của cả ba mô hình đều nhỏ, vì tín hiệu giá đơn giản hơn và mô hình khó quá khớp hơn.

Biểu đồ phương sai CV:

![Phương sai CV trên d1](../../results/figures/d1_adv_cv_variance.png)

![Phương sai CV trên d2](../../results/figures/d2_adv_cv_variance.png)

### 5.4.2 Dự đoán so với thực tế và phần dư

![Dự đoán so với thực tế của mô hình tốt nhất trên d1](../../results/figures/d1_best_adv_pred_vs_actual.png)

![Phần dư của mô hình tốt nhất trên d1](../../results/figures/d1_best_adv_residuals.png)

![Dự đoán so với thực tế của mô hình tốt nhất trên d2](../../results/figures/d2_best_adv_pred_vs_actual.png)

![Phần dư của mô hình tốt nhất trên d2](../../results/figures/d2_best_adv_residuals.png)

### 5.4.3 Sai số theo phân khúc giá

Tập test được chia thành bốn phân khúc theo giá thật (Q1 đến Q4). Số liệu lấy từ `results/d1_segment_errors.csv` và `results/d2_segment_errors.csv`.

**d1 (King County, USD, mô hình XGBoost)**

| Phân khúc | Số mẫu | Giá thật min | Giá thật max | MAE | RMSE | MAPE (%) | RMSLE |
|---|---|---|---|---|---|---|---|
| Thấp (Q1) | 1094 | 78000 | 320000 | 34156.25 | 50245.93 | 15.16 | 0.1975 |
| Trung bình (Q2) | 1088 | 320600 | 450000 | 38247.69 | 57388.36 | 9.96 | 0.1380 |
| Cao (Q3) | 1088 | 452000 | 650000 | 49589.45 | 69032.36 | 9.12 | 0.1332 |
| Siêu sang (Q4) | 1051 | 651000 | 5110800 | 124287.03 | 196254.59 | 11.48 | 0.1627 |

Q2 và Q3 có RMSLE thấp nhất. Q1 có RMSLE cao nhất trong bốn nhóm, nghĩa là sai số tương đối lớn ở nhà rẻ. Q4 có sai số tuyệt đối lớn nhất (MAE 124287.03 USD), nhưng sai số tương đối ở mức trung bình.

Một ví dụ sai số lớn trên d1 (từ `results/d1_top5_errors.csv`): căn nhà ở dòng 4214 có `sqft_living = 7120`, `grade = 12`, giá thật 900.000 USD nhưng mô hình dự đoán khoảng 2.718.613 USD. Trường hợp này cho thấy các ngoại lệ về mặt đặc trưng và giá khiến mô hình lệch mạnh.

**d2 (Indian Urban, Lakhs, mô hình LightGBM)**

| Phân khúc | Số mẫu | Giá thật min | Giá thật max | MAE | RMSE | MAPE (%) | RMSLE |
|---|---|---|---|---|---|---|---|
| Thấp (Q1) | 3999 | 5.32 | 53.9 | 9.89 | 13.19 | 29.15 | 0.2980 |
| Trung bình (Q2) | 3998 | 53.91 | 95.98 | 17.37 | 23.01 | 23.77 | 0.2736 |
| Cao (Q3) | 3998 | 95.99 | 175.67 | 27.38 | 35.82 | 20.95 | 0.2620 |
| Siêu sang (Q4) | 3999 | 175.73 | 3334.92 | 75.77 | 139.71 | 21.27 | 0.3322 |

Q3 có RMSLE thấp nhất (0.2620). Q1 có MAPE cao nhất (29.15%). Q4 có RMSLE cao nhất (0.3322) và RMSE lớn nhất (139.71 Lakhs), vì nhóm này có đuôi giá rất dài.

Một ví dụ trên d2 (từ `results/d2_top5_errors.csv`): căn nhà ở dòng 8030, thuộc Mumbai và loại Premium, có giá thật 3334.92 Lakhs nhưng dự đoán chỉ 845.98 Lakhs. Đây là ngoại lệ về giá, nằm ngoài phần lớn dữ liệu train.

---

## 5.5 So sánh tổng hợp 9 mô hình và thảo luận trung thực

### 5.5.1 Bảng so sánh trên d1 (King County, USD)

| Mô hình | R2 | RMSE | RMSLE | MAE | MAPE (%) | Thời gian train (s) | CV R2 (mean) | CV RMSLE (mean) |
|---|---|---|---|---|---|---|---|---|
| Linear Regression (OLS) | 0.8717 | 133412.02 | 0.1855 | 74431.08 | 13.84 | - | 0.7828 | 0.1834 |
| Ridge Regression (L2) | 0.8717 | 133409.32 | 0.1855 | 74431.32 | 13.84 | - | 0.7828 | 0.1834 |
| Lasso Regression (L1) | 0.8716 | 133478.56 | 0.1862 | 74716.70 | 13.92 | - | 0.7853 | 0.1840 |
| Decision Tree (Unconstrained) | 0.7669 | 179862.55 | 0.2517 | 100461.04 | 18.32 | 0.47 | 0.7493 | 0.2528 |
| Decision Tree (Tuned) | 0.7871 | 171862.36 | 0.2206 | 91970.86 | 16.27 | 0.28 | 0.7869 | 0.2146 |
| Random Forest (Tuned) | 0.8766 | 130866.49 | 0.1779 | 69789.22 | 12.59 | 5.53 | 0.8604 | 0.1746 |
| MLPRegressor (Tuned) | 0.8835 | 127148.67 | 0.1806 | 71851.96 | 13.39 | 21.55 | 0.7667 | 0.1881 |
| XGBoost (Tuned) | **0.9133** | **109711.51** | **0.1599** | **60995.00** | **11.44** | 3.29 | 0.8964 | 0.1584 |
| LightGBM (Tuned) | 0.9103 | 111567.41 | 0.1605 | 61398.70 | 11.52 | 1.73 | 0.8983 | 0.1586 |

Thời gian train của nhóm tuyến tính không được ghi trong `summary_comparison.csv`, nên để trống bằng dấu gạch ngang.

### 5.5.2 Bảng so sánh trên d2 (Indian Urban, Lakhs)

| Mô hình | R2 | RMSE | RMSLE | MAE | MAPE (%) | Thời gian train (s) | CV R2 (mean) | CV RMSLE (mean) |
|---|---|---|---|---|---|---|---|---|
| Linear Regression (OLS) | 0.7261 | 78.65 | 0.3154 | 35.54 | 25.97 | - | 0.7551 | 0.3148 |
| Ridge Regression (L2) | 0.7261 | 78.65 | 0.3154 | 35.54 | 25.97 | - | 0.7551 | 0.3148 |
| Lasso Regression (L1) | 0.7263 | 78.62 | 0.3154 | 35.54 | 25.97 | - | 0.7553 | 0.3148 |
| Decision Tree (Unconstrained) | 0.5389 | 102.05 | 0.4295 | 48.15 | 36.39 | 1.38 | 0.5417 | 0.4305 |
| Decision Tree (Tuned) | 0.7386 | 76.83 | 0.3188 | 35.33 | 26.02 | 0.74 | 0.7686 | 0.3198 |
| Random Forest (Tuned) | 0.7563 | 74.18 | 0.2984 | 33.17 | 24.29 | 3.47 | 0.7867 | 0.2974 |
| MLPRegressor (Tuned) | **0.7635** | **73.08** | 0.2933 | 32.66 | 23.74 | 27.66 | 0.7911 | 0.2932 |
| XGBoost (Tuned) | 0.7626 | 73.22 | 0.2928 | 32.62 | 23.80 | 6.26 | 0.7942 | 0.2912 |
| LightGBM (Tuned) | 0.7619 | 73.33 | **0.2927** | **32.60** | 23.79 | 2.01 | 0.7939 | 0.2913 |

Biểu đồ so sánh:

![So sánh R2 của 9 mô hình](../../results/figures/summary_comparison_r2.png)

![So sánh RMSLE của 9 mô hình](../../results/figures/summary_comparison_rmsle.png)

### 5.5.3 Nhận xét trung thực

* **Trên d1, boosting vượt rõ rệt.** XGBoost giảm RMSLE từ 0.1779 (Random Forest) xuống 0.1599, tức giảm khoảng 10.1% sai số tương đối trên thang log. R2 tăng từ 0.8766 lên 0.9133. LightGBM gần như ngang XGBoost (RMSLE 0.1605) nhưng nhanh hơn gần hai lần (1.73 s so với 3.29 s).
* **Trên d2, lợi ích của mô hình nâng cao nhỏ.** LightGBM (RMSLE 0.2927), XGBoost (0.2928) và MLP (0.2933) đều tốt hơn Random Forest (0.2984), nhưng chỉ khoảng 0.005 đến 0.006 RMSLE, tương đương R2 tăng khoảng 0.006 đến 0.007. Mức chênh này nhỏ hơn độ lệch chuẩn CV của mô hình (khoảng 0.0036 đến 0.0037), nên không nên kết luận boosting luôn vượt trội trên mọi bộ dữ liệu. MLP có R2 test cao nhất trên d2 (0.7635) và RMSE thấp nhất (73.08 Lakhs), còn LightGBM có RMSLE và MAE thấp nhất.
* **Lý do d2 khó vượt trội.** Như đã thấy ở mục 5.3.5, bốn đặc trưng đầu chiếm 96% đến 98% gain. Phần sai số còn lại nằm ở Q1 và Q4, và có thể chứa nhiều biến động thị trường mà bộ dữ liệu không ghi lại.
* **Decision Tree không tinh chỉnh bị quá khớp rõ rệt.** Trên d2, R2 test chỉ đạt 0.5389 dù R2 train là 1.0. Tinh chỉnh `max_depth` và `min_samples_leaf` cải thiện R2 test lên 0.7386.

### 5.5.4 Hạn chế về việc chọn mô hình

`main.py --save-best-models` chọn mô hình tốt nhất cho mỗi bộ theo RMSLE thấp nhất trên tập test. Cách chọn này có thể làm kết quả hơi lạc quan, vì tập test đã được dùng để so sánh. Trên CV, XGBoost và LightGBM gần như ngang nhau: d1 có RMSLE CV 0.1584 so với 0.1586, còn d2 có 0.2912 so với 0.2913. Các chênh lệch này đều nhỏ hơn 0.0002, và nằm trong một độ lệch chuẩn CV (khoảng 0.0036). Vì vậy việc chọn XGBoost cho d1 và LightGBM cho d2 nên được xem là hợp lý nhưng không tuyệt đối. Hướng cải thiện là dùng nested CV hoặc một tập validation riêng biệt cho bước chọn mô hình.

### 5.5.5 Bàn giao checkpoint cho thành viên phụ trách ứng dụng

Các mô hình tốt nhất được lưu tại:

* `models/d1_best_pipeline.pkl`: `XGBoost (Tuned)`, dự đoán trên thang USD.
* `models/d2_best_pipeline.pkl`: `LightGBM (Tuned)`, dự đoán trên thang Lakhs.
* `models/best_models_metadata.json`: ghi tên mô hình, các chỉ số và hợp đồng `TransformedTargetRegressor(log1p/expm1)`.

Nhờ hợp đồng này, `app.py` chỉ cần gọi `predict` và nhận giá gốc, không cần áp dụng `expm1` thêm lần nào. Thành viên phụ trách `app.py` và Chương 6 có thể dùng trực tiếp các tệp trên.
