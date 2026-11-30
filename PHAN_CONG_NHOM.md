# Kế hoạch phân công nhiệm vụ nhóm: Dự đoán giá bất động sản (House Price Prediction)

**Môn học:** Học máy (Machine Learning) - Học viện Công nghệ Bưu chính Viễn thông (PTIT)  
**Quy mô nhóm:** 4 thành viên | **Dữ liệu thực nghiệm:** 2 bộ (King County & Indian Urban Housing) | **Mô hình triển khai:** 6 thuật toán hồi quy + Demo Web App tương tác

---

## 1. Danh sách thành viên và phân vai chuyên môn

| STT | Họ và tên | Vai trò chuyên môn | Nhiệm vụ kỹ thuật chính | Chương Báo cáo phụ trách |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **Tuấn (Trưởng nhóm)** | **Data & Baseline Lead** | Tiền xử lý, chia tập chống rò rỉ, hệ thống 95 tests, mô hình **Linear Regression, Ridge / Lasso** | **Chương 1, 2 & 3** |
| **2** | **Dũng** | **Tree Models & Visualization Lead** | Mô hình **Decision Tree, Random Forest**, thư viện đồ thị trực quan `common/plots.py` | **Chương 4** |
| **3** | **Tùng** | **Advanced Models & Pipeline Lead** | Mô hình **XGBoost / LightGBM, MLP (Neural Net)**, kiến trúc `common/pipeline.py`, `common/metrics.py` | **Chương 5** |
| **4** | **Hùng** | **Model Deployment & Evaluation Lead** | Xây dựng **Streamlit Web App (`app.py`)**, điều phối `main.py`, **Phân tích sai số (Error Analysis)** | **Chương 6 + Tổng biên tập báo cáo** |

---

## 2. Cơ chế phối hợp nhóm (Mô hình Dữ liệu Sạch Tập trung - ĐÃ HOÀN TẤT BÀN GIAO)

Nhóm áp dụng quy trình làm việc chuẩn mực trong kỹ nghệ dữ liệu nhằm tránh chồng chéo công việc:

* **Tuấn (Người 1 - Data Lead):** Đã hoàn tất toàn bộ giai đoạn nặng nhất về dữ liệu, bàn giao thành phẩm sẵn sàng cho 3 thành viên còn lại:
  * **4 file dữ liệu sẵn sàng cho huấn luyện và kiểm thử (`data/processed/`):**
    * `d1_train.csv` (17,291 dòng × 22 cột) & `d1_test.csv` (4,321 dòng × 22 cột): Chia theo nhóm `id` bằng `GroupShuffleSplit` (tỉ lệ 80/20, `random_state=42`), triệt tiêu 100% rò rỉ ID nhà.
    * `d2_train.csv` (63,973 dòng × 17 cột) & `d2_test.csv` (15,994 dòng × 17 cột): Chia ngẫu nhiên 80/20 từ dữ liệu đã lọc bỏ căn hộ ngoại lai `< 100 sqft`.
    * Cùng 2 file toàn bộ đã làm sạch: `d1_clean.csv` (21,612 dòng) và `d2_clean.csv` (79,967 dòng).
  * **2 file cấu hình đặc trưng chuẩn:** `d1/config_d1.py` và `d2/config_d2.py` phân loại sẵn các nhóm biến `TARGET`, `NUM`, `CAT`, `ORD` để đưa trực tiếp vào `ColumnTransformer`.
  * **Hệ thống kiểm thử tự động toàn diện:** 95 ca test tự động trong thư mục `tests/` cùng báo cáo kiểm định chất lượng `reports/TEST_REPORT.md` chứng minh dữ liệu đạt 100% độ toàn vẹn, 0% rò rỉ (no data leakage) và tái lập tuyệt đối (reproducible).
* **Dũng (Người 2), Tùng (Người 3) & Hùng (Người 4):** **KHÔNG cần phải tải dữ liệu thô hay viết lại code tiền xử lý**. 
  * Dũng & Tùng đọc trực tiếp 4 file `d1_train.csv`, `d1_test.csv`, `d2_train.csv`, `d2_test.csv` và import các danh mục đặc trưng từ `config_d1.py`, `config_d2.py` để tập trung toàn lực vào huấn luyện mô hình, tinh chỉnh siêu tham số.
  * Hùng lấy các model đã huấn luyện xong (file `.pkl`) kết nối vào Web Demo và tổng hợp phân tích sai số.

---

## 3. Bảng phân công nhiệm vụ chi tiết từng thành viên

### Thành viên 1: Tuấn (Data & Baseline Lead)

#### Mảng Dữ liệu & Tiền xử lý (ĐÃ HOÀN THÀNH 100%)
- [x] **Khám phá & Đánh giá dữ liệu (EDA):** Phân tích tương quan, phân phối biến mục tiêu, phát hiện ngoại lai và missing values trên cả 2 dataset.
- [x] **Tiền xử lý và chia tập dữ liệu chuẩn hóa (`data/processed/`):**
  - **King County (`d1_train.csv` & `d1_test.csv`):** Loại bỏ bản ghi lỗi nhập liệu `bedrooms == 33` (`id = 15870`), trích xuất thời gian bán `sale_year`, `sale_month`, tạo đặc trưng tuổi nhà `house_age = sale_year - yr_built` và cờ cải tạo `renovated`. Tách train/test bằng `GroupShuffleSplit` theo nhóm `id` đảm bảo không rò rỉ lịch sử bán của cùng một căn nhà.
  - **Indian Urban Housing (`d2_train.csv` & `d2_test.csv`):** Loại bỏ cột `Property_ID`, loại bỏ 33 căn ngoại lai diện tích ảo `< 100 sqft`, kiểm tra logic tầng (`Floor <= Total_Floors`) và diện tích (`Carpet <= Super`). Chia ngẫu nhiên 80/20 từ `train.csv` (cô lập file `test.csv` của Kaggle do không có nhãn).
- [x] **Đóng gói file cấu hình đặc trưng:** `d1/config_d1.py` và `d2/config_d2.py` chuẩn hóa 4 nhóm biến (`TARGET`, `NUM`, `CAT`, `ORD`).
- [x] **Hệ thống kiểm thử tự động & Báo cáo kỹ thuật:** Viết `prepare_data.py`, `check_data.py`, bộ test 95 tests trong `tests/` và xuất báo cáo `reports/TEST_REPORT.md`, `BAO_CAO_TIEN_XU_LY_NGUOI_1.md`.

#### Thuật toán phụ trách (ĐÃ HOÀN TẤT 100% trong common/models/linear.py)
- [x] **Thuật toán 1: Linear Regression (Hồi quy tuyến tính OLS - Baseline)**
  - Huấn luyện trên cả 2 bộ (`d1_train` và `d2_train`).
  - Áp dụng biến đổi mục tiêu $\ln(1+y)$ và chuẩn hóa biến số qua `StandardScaler`.
  - Phân tích hiện tượng đa cộng tuyến hoàn hảo giữa các biến diện tích (`sqft_above + sqft_basement = sqft_living`), tính hệ số phóng đại phương sai (VIF).
  - Đo lường $R^2$, RMSLE, MAE, MAPE (CV 5-fold và tập Test).
- [x] **Thuật toán 2: Ridge & Lasso Regression (Hồi quy điều quy L2 & L1)**
  - Tinh chỉnh siêu tham số điều quy `alpha` bằng 5-fold Cross-Validation (`RidgeCV`, `LassoCV`).
  - Phân tích Lasso để phát hiện các đặc trưng bị triệt tiêu hệ số về 0 (Feature Selection).
  - Đánh giá vai trò của Regularization trong việc ổn định ma trận hiệp phương sai so với Linear Regression thông thường.
  - Xuất bảng số liệu đo lường thực nghiệm: `results/baseline_linear_results.csv`.
- [x] **Biên soạn Báo cáo học thuật:** Hoàn thành trọn vẹn văn bản chi tiết cho **Chương 1, Chương 2 và Chương 3** tại `reports/chapters/chuong_1_2_3_tuan.md`.

---

### Thành viên 2: Dũng (Tree Models & Visualization Lead)

#### Mảng việc chung & Đồ thị trực quan
- [ ] Đọc trực tiếp 4 file dữ liệu sạch từ `data/processed/`.
- [ ] Xây dựng mô-đun đồ thị trực quan dùng chung `common/plots.py`:
  - Biểu đồ Predicted vs Actual trên tập Test cho các mô hình.
  - Biểu đồ phân phối phần dư (Residual Plots) để kiểm định tính phân phối chuẩn của sai số.
  - Đồ thị đường cong Overfitting: $R^2$ của Train vs Test theo độ sâu `max_depth`.
  - Trực quan hóa một cây quyết định nông (`max_depth = 3`) minh họa cơ chế phân nhánh chia cắt không gian.
  - Biểu đồ xếp hạng mức độ quan trọng đặc trưng (Feature Importance) từ Random Forest trên cả 2 dataset.
  - Biểu đồ cột đối sánh tổng hợp hiệu năng giữa các mô hình phục vụ Chương 6.

#### Thuật toán phụ trách
- [ ] **Thuật toán 3: Decision Tree Regressor (Cây quyết định hồi quy)**
  - Viết code mô hình trong `common/models/trees.py`.
  - Tuning siêu tham số: `max_depth`, `min_samples_split`, `min_samples_leaf`, tiêu chuẩn phân nhánh (squared_error, friedman_mse).
  - Phân tích hiện tượng quá khớp (Overfitting) nghiêm trọng khi cây phát triển tự do không giới hạn độ sâu.
- [ ] **Thuật toán 4: Random Forest Regressor (Rừng ngẫu nhiên - Kỹ thuật Bagging)**
  - Viết code mô hình trong `common/models/trees.py`.
  - Tuning siêu tham số: `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`.
  - Phân tích cơ chế giảm phương sai (Variance Reduction) thông qua kỹ thuật lấy mẫu lặp lại (Bootstrap Aggregating) và chọn ngẫu nhiên tập con đặc trưng so với Decision Tree đơn lẻ.

---

### Thành viên 3: Tùng (Advanced Models & Pipeline Lead)

#### Mảng việc chung & Hạ tầng Pipeline
- [ ] Đọc trực tiếp 4 file dữ liệu sạch từ `data/processed/` và cấu hình từ `config_d1.py`, `config_d2.py`.
- [ ] Xây dựng khung pipeline tiền xử lý chuẩn mực `common/pipeline.py`:
  - Sử dụng `ColumnTransformer`: `OneHotEncoder(handle_unknown='ignore')` cho `CAT`, `OrdinalEncoder` cho `ORD`, `StandardScaler` và `SimpleImputer` cho `NUM`.
  - Tích hợp `TransformedTargetRegressor` cho biến đổi nhãn $\ln(1+y)$ và suy luận ngược $\exp(\hat{y}) - 1$.
  - Cấu hình 5-Fold Cross Validation đồng bộ.
- [ ] Xây dựng mô-đun đo lường thống nhất `common/metrics.py`: Tính toán $R^2$, MAE, RMSE, RMSLE, MAPE trên thang đo giá trị gốc.

#### Thuật toán phụ trách
- [ ] **Thuật toán 5: Multi-Layer Perceptron Regressor (Mạng nơ-ron đa tầng - MLPRegressor)**
  - Viết code mô hình trong `common/models/neural_boost.py`.
  - Đảm bảo dữ liệu đầu vào được chuẩn hóa thang đo tuyệt đối (`StandardScaler`).
  - Tuning cấu trúc mạng: `hidden_layer_sizes` (ví dụ: (128, 64) hoặc (100, 50, 25)), hàm kích hoạt (`relu`), tốc độ học ban đầu `learning_rate_init`, hệ số phạt trọng số `alpha` (L2 penalty).
  - Bật `early_stopping=True`, vẽ biểu đồ hàm mất mát (Loss Curve) qua các epoch huấn luyện.
- [ ] **Thuật toán 6: Gradient Boosting (XGBoost hoặc LightGBM - Mô hình mạnh nhất)**
  - Viết code mô hình trong `common/models/neural_boost.py`.
  - Tuning siêu tham số nâng cao: `n_estimators`, `learning_rate` ($\eta$), `max_depth`, `subsample`, `colsample_bytree`, `reg_alpha` (L1), `reg_lambda` (L2).
  - Áp dụng Early Stopping trên tập validation để ngăn chặn Overfitting.
  - Xuất ra 2 file checkpoint hoàn chỉnh: `models/d1_best_pipeline.pkl` và `models/d2_best_pipeline.pkl` bàn giao cho Hùng.

---

### Thành viên 4: Hùng (Model Deployment & Evaluation Lead)

#### Mảng Triển khai ứng dụng & Phân tích sai số
- [ ] Xây dựng **Demo Web App tương tác bằng Streamlit (`app.py`)**:
  - Tích hợp bộ chuyển đổi thị trường động trên Sidebar (King County USD $\leftrightarrow$ Indian Urban Lakhs).
  - Tự động load 2 pipeline đã huấn luyện tốt nhất từ `models/d1_best_pipeline.pkl` và `models/d2_best_pipeline.pkl`.
  - Thiết kế form nhập liệu trực quan kèm tính năng "Tải nhà mẫu ngẫu nhiên từ Test" (Random Sample) để kiểm thử nhanh mà không cần nhập tay 20 ô số liệu.
  - Hiển thị mức giá dự đoán nổi bật kèm bản đồ định vị vị trí (Folium/Plotly) và khoảng tin cậy.
- [ ] Hoàn thiện file điều phối thí nghiệm `main.py`: Chạy tự động lần lượt cả 6 mô hình trên 2 dataset và xuất bảng tổng kết đối sánh vào `results/summary_comparison.csv`.
- [ ] **Phân tích sai số chuyên sâu (Error Analysis):**
  - Lọc ra top 5 căn nhà có sai số dự đoán lớn nhất (Residual cao nhất) trên tập Test ở cả 2 dataset.
  - Phân tích nguyên nhân mô hình đoán sai: do nhà có diện tích dị biệt, nhà thuộc phân khúc siêu sang, lỗi nhập liệu thực tế hay thiếu thông tin khu vực.
- [ ] **Tổng biên tập Báo cáo (Lead Report Editor):**
  - Tiếp nhận các chương văn bản từ Tuấn, Dũng và Tùng.
  - Định dạng chuẩn đồ án tốt nghiệp PTIT: căn lề, mục lục, bảng biểu, danh mục hình vẽ, trích dẫn tài liệu tham khảo khoa học, đóng gói thành 1 file báo cáo duy nhất.

---

## 4. Kế hoạch viết báo cáo (Phân chia 6 Chương chuẩn mực)

| Chương trong Báo cáo | Nội dung chi tiết | Người viết chính | Trạng thái |
|---|---|:---:|:---:|
| **Chương 1: Giới thiệu & Khám phá dữ liệu (EDA)** | Giới thiệu bài toán dự đoán giá bất động sản, bối cảnh 2 thị trường (King County & Indian Urban), thống kê mô tả, phân tích biểu đồ phân phối giá, tương quan giữa các đặc trưng | **Tuấn** | **Đã hoàn tất** |
| **Chương 2: Đánh giá chất lượng & Tiền xử lý** | Phân tích giá trị khuyết thiếu và trùng lặp (0%), xử lý ngoại lai 33 phòng ngủ và 33 căn diện tích ảo `< 100 sqft`, kỹ thuật GroupShuffleSplit chống rò rỉ ID, kết quả nghiệm thu 95 tests | **Tuấn** | **Đã hoàn tất** |
| **Chương 3: Hồi quy tuyến tính & Baseline Models** | Cơ sở toán học OLS, đa cộng tuyến hoàn hảo và VIF, cơ chế phạt L1/L2 của Ridge và Lasso, kết quả thực nghiệm R² và RMSLE của nhóm Baseline | **Tuấn** | **Đã hoàn tất** |
| **Chương 4: Nhóm mô hình dựa trên Cây (Tree-based)** | Cơ chế thuật toán Decision Tree, hiện tượng quá khớp (Overfitting) khi tăng độ sâu; nguyên lý Ensemble Bagging của Random Forest giúp giảm phương sai; phân tích Feature Importance | **Dũng** | Chờ thực hiện |
| **Chương 5: Nhóm mô hình Nâng cao (Boosting & Neural Net)** | Kiến trúc mạng nơ-ron đa tầng MLPRegressor, cơ chế lan truyền ngược và Loss curve; nguyên lý Gradient Boosting của XGBoost/LightGBM; kỹ thuật Early Stopping và Tuning siêu tham số | **Tùng** | Chờ thực hiện |
| **Chương 6: Đánh giá so sánh, Phân tích sai số & Triển khai Demo** | Bảng đối sánh tổng hợp 6 mô hình trên 2 dataset (R², RMSLE, MAE, MAPE, Training time); Phân tích sai số chuyên sâu (Error Analysis); Kiến trúc và hướng dẫn sử dụng ứng dụng Streamlit Web Demo; Kết luận và hướng phát triển | **Hùng** *(Tổng hợp cùng cả nhóm)* | Chờ thực hiện |

---

## 5. Cấu trúc thư mục dự án hoàn chỉnh

```text
BTL/
├── data/
│   ├── raw/                         # Dữ liệu gốc (kc_house_data.csv, train.csv, test.csv)
│   └── processed/                   # [CẢ NHÓM DÙNG CHUNG - ĐÃ CÓ SẴN]
│       ├── d1_train.csv             # King County Train (17,291 dòng × 22 cột)
│       ├── d1_test.csv              # King County Test  (4,321 dòng × 22 cột)
│       ├── d2_train.csv             # Indian Urban Train (63,973 dòng × 17 cột)
│       ├── d2_test.csv              # Indian Urban Test  (15,994 dòng × 17 cột)
│       ├── d1_clean.csv             # Toàn bộ Bộ 1 đã làm sạch (21,612 dòng)
│       └── d2_clean.csv             # Toàn bộ Bộ 2 đã làm sạch (79,967 dòng)
├── d1/                              # [Tuấn phụ trách]
│   ├── clean_d1.py                  # Module làm sạch Bộ 1
│   └── config_d1.py                 # Cấu hình đặc trưng Bộ 1 (TARGET, NUM, CAT, ORD)
├── d2/                              # [Tuấn phụ trách]
│   ├── clean_d2.py                  # Module làm sạch Bộ 2
│   └── config_d2.py                 # Cấu hình đặc trưng Bộ 2 (TARGET, NUM, CAT, ORD)
├── common/                          # [Cả nhóm phối hợp triển khai mô hình]
│   ├── pipeline.py                  # Tùng: Xây dựng ColumnTransformer và Pipeline
│   ├── metrics.py                   # Tùng: Xây dựng các hàm tính chỉ số đánh giá
│   ├── plots.py                     # Dũng: Thư viện vẽ biểu đồ phân tích và so sánh
│   └── models/
│       ├── linear.py                # Tuấn: Linear Regression, Ridge, Lasso
│       ├── trees.py                 # Dũng: Decision Tree, Random Forest
│       └── neural_boost.py          # Tùng: MLPRegressor, XGBoost / LightGBM
├── tests/                           # [Hệ thống kiểm thử tự động - 95 tests passed]
│   ├── test_clean.py                # Unit test logic làm sạch dữ liệu
│   ├── test_split.py                # Kiểm tra phân chia dữ liệu, không rò rỉ ID
│   ├── test_config.py               # Kiểm tra tính khớp nối schema config
│   ├── test_data_integrity.py       # Kiểm tra missing, dtypes, phạm vi giá trị
│   ├── test_reproducibility.py      # Kiểm tra tái lập bằng hash SHA-256
│   ├── test_smoke.py                # Pipeline tối thiểu (Ridge vs Dummy)
│   ├── test_fault_injection.py      # Kiểm thử tiêm lỗi đột biến
│   └── test_audit_independent.py    # Kiểm thử độc lập toàn diện
├── reports/                         # Báo cáo kiểm định chất lượng độc lập
│   ├── TEST_REPORT.md               # Báo cáo nghiệm thu kỹ thuật chính thức
│   └── INDEPENDENT_TEST_REPORT.md   # Báo cáo kiểm định độc lập ban đầu
├── models/                          # [Lưu trữ các pipeline hoàn chỉnh sau khi huấn luyện]
│   ├── d1_best_pipeline.pkl         # Checkpoint mô hình tốt nhất Bộ 1
│   └── d2_best_pipeline.pkl         # Checkpoint mô hình tốt nhất Bộ 2
├── results/                         # [Lưu kết quả thí nghiệm]
│   └── summary_comparison.csv       # Bảng tổng hợp số liệu so sánh 6 mô hình
├── app.py                           # [Hùng: Ứng dụng Streamlit Web Demo tương tác]
├── main.py                          # [Hùng: Script tự động chạy 6 mô hình và xuất kết quả]
├── prepare_data.py                  # Script tiền xử lý và chia tập dữ liệu
├── check_data.py                    # Script kiểm tra nhanh tính toàn vẹn dữ liệu
├── BAO_CAO_TIEN_XU_LY_NGUOI_1.md    # Báo cáo chi tiết tiền xử lý dữ liệu của Tuấn
└── requirements.txt                 # Danh mục thư viện Python của dự án
```

---

## 6. Lịch trình và Mốc bàn giao (Milestones)

* **Mốc 1 (Hoàn thành):** Tuấn bàn giao dữ liệu processed sạch, 2 file config và bộ 95 unit tests.
* **Mốc 2 (Tuần tiếp theo):** 
  * Tùng hoàn thiện `common/pipeline.py` và `common/metrics.py`.
  * Dũng dựng xong các hàm vẽ biểu đồ trong `common/plots.py`.
  * Hùng dựng sẵn khung giao diện Streamlit mẫu `app.py`.
* **Mốc 3:**
  * Tuấn hoàn thành huấn luyện Linear, Ridge, Lasso (`common/models/linear.py`).
  * Dũng hoàn thành huấn luyện Decision Tree, Random Forest (`common/models/trees.py`).
  * Tùng hoàn thành huấn luyện MLP, XGBoost (`common/models/neural_boost.py`) và xuất file `.pkl`.
* **Mốc 4 (Về đích):**
  * Hùng kết nối file `.pkl` vào `app.py`, chạy `main.py` xuất bảng kết quả tổng hợp `summary_comparison.csv`.
  * Hùng thực hiện Phân tích sai số (Error Analysis) và tổng biên tập toàn bộ Báo cáo 6 chương.
  * Cả nhóm nghiệm thu tổng thể trước ngày bảo vệ.
