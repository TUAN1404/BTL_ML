# CHƯƠNG 6: ĐÁNH GIÁ TỔNG HỢP, PHÂN TÍCH SAI SỐ VÀ TRIỂN KHAI ỨNG DỤNG WEB DEMO

> **Trạng thái tài liệu:** Bản dựng khung (`T-06`, Phase 4A). Mục **6.3** đã hoàn thiện theo mã nguồn `app.py` thực tế. Các mục **6.1**, **6.2**, **6.4** đang giữ `[Placeholder]` cho các số liệu thực nghiệm cuối cùng sau khi tích hợp `common/models/neural_boost.py` (`T-03`) và hoàn tất kiểm thử End-to-End (`T-08`). Tuyệt đối không suy diễn hoặc tự điền số liệu chưa đo.

---

## 6.1. Tổng hợp và đối sánh hiệu năng các nhóm mô hình

### 6.1.1. Bảng tổng hợp kết quả thực nghiệm trên tập Test

Nguồn dữ liệu duy nhất: `results/summary_comparison.csv` (xuất từ `main.py --save-best-models`).

#### Bộ 1: King County House Sales (`King County (USD) (Test)`)

| Model                                                                                     | R²  | RMSE (USD) | RMSLE | MAE (USD) | MAPE (%) | Training Time (s) | CV R² (mean) | CV RMSLE (mean) |
| ----------------------------------------------------------------------------------------- | --- | ---------- | ----- | --------- | -------- | ----------------- | ------------ | --------------- |
| `[Placeholder: điền toàn bộ dòng King County từ results/summary_comparison.csv sau T-03]` | —   | —          | —     | —         | —        | —                 | —            | —               |

#### Bộ 2: Indian Urban Housing (`Indian Urban (Lakhs) (Test)`)

| Model                                                                                      | R²  | RMSE (Lakhs) | RMSLE | MAE (Lakhs) | MAPE (%) | Training Time (s) | CV R² (mean) | CV RMSLE (mean) |
| ------------------------------------------------------------------------------------------ | --- | ------------ | ----- | ----------- | -------- | ----------------- | ------------ | --------------- |
| `[Placeholder: điền toàn bộ dòng Indian Urban từ results/summary_comparison.csv sau T-03]` | —   | —            | —     | —           | —        | —                 | —            | —               |

### 6.1.2. Biểu đồ đối sánh trực quan

- `[Placeholder: chèn results/figures/summary_comparison_r2.png]`
- `[Placeholder: chèn results/figures/summary_comparison_rmsle.png]`

### 6.1.3. Nhận xét và đánh giá chuyên sâu

- `[Placeholder — T-07]:` So sánh mô hình đạt `RMSLE` thấp nhất và `R²` cao nhất trên từng thị trường, phân tích sự đánh đổi giữa độ chính xác dự báo và `Training Time (s)` dựa trên số liệu đo thực tế.
- `[Placeholder — T-07]:` Đối chiếu hành vi của cùng một họ mô hình giữa hai thị trường (King County dữ liệu giao dịch thực tế với biến không gian `(lat, long, zipcode)` và `grade` vs Indian Urban dữ liệu tổng hợp có tính đa cộng tuyến cao giữa `Super_Area_SqFt` và `Carpet_Area_SqFt`).

---

## 6.2. Phân tích sai số chuyên sâu (Error Analysis)

Nguồn dữ liệu: `scripts/error_analysis.py --model-source pkl` (xuất `results/d1_top5_errors.csv`, `results/d2_top5_errors.csv`, `results/d1_segment_errors.csv`, `results/d2_segment_errors.csv`).

### 6.2.1. Top 5 mẫu có sai số tuyệt đối (`Abs_Error`) và sai số phần trăm (`Pct_Error (%)`) lớn nhất

Tiêu chí chọn Top 5 chính được sắp xếp theo `Abs_Error` giảm dần (lưu tại `results/d1_top5_errors.csv` và `results/d2_top5_errors.csv`), đồng thời bổ sung bảng Top 5 theo `Pct_Error (%)` giảm dần để đánh giá sai số tương đối ở phân khúc giá thấp/trung bình:

- **King County (`d1_test.csv`):** `[Placeholder — chèn bảng Top 5 theo Abs_Error từ results/d1_top5_errors.csv và bảng Top 5 theo Pct_Error (%) sau T-03, định danh bằng test_row_index]`
- **Indian Urban (`d2_test.csv`):** `[Placeholder — chèn bảng Top 5 theo Abs_Error từ results/d2_top5_errors.csv và bảng Top 5 theo Pct_Error (%) sau T-03, định danh bằng test_row_index]`

### 6.2.2. Thống kê sai số theo 4 phân khúc giá (Quartiles Q1–Q4)

- `[Placeholder — chèn bảng 4 phân khúc giá (Thấp Q1, Trung bình Q2, Cao Q3, Siêu sang Q4) với các chỉ số count, MAE, RMSE, MAPE (%), RMSLE cho cả D1 và D2 sau T-03]`

### 6.2.3. Phân tích nguyên nhân sai số (Tách biệt bằng chứng dữ liệu vs giả thuyết)

Theo phân công tại `PHAN_CONG_NHOM.md`, các nguyên nhân sai số được phân tích theo 4 nhóm cụ thể (diện tích dị biệt, siêu sang, lỗi nhập liệu thực tế, thiếu thông tin khu vực), tách biệt rạch ròi giữa **Bằng chứng từ dữ liệu** và **Giả thuyết**:

1. **Bằng chứng từ dữ liệu (Quan sát định lượng trực tiếp trên `d1_test.csv`, `d2_test.csv`):**
   - **(1) Nhà có diện tích dị biệt & (2) Phân khúc siêu sang (Q4 — Heavy-tailed):** Mật độ mẫu huấn luyện thưa tại các căn nhà có giá trị cực trị (`waterfront = 1`, `grade >= 11`, `sqft_living` rất lớn ở D1; hoặc bất động sản diện tích lớn ở D2).
   - **Hiệu ứng khuếch đại khi nghịch đảo $\exp(\hat{z}) - 1$:** Một sai lệch nhỏ trên không gian $\log(1 + y)$ (`Log_Error`) khi biến đổi ngược về thang gốc sẽ tạo ra `Abs_Error` lớn hơn đáng kể ở phân khúc giá cao.
   - **(3) Lỗi nhập liệu thực tế / các điểm dữ liệu biên:** Các mẫu biên có mặt trong tập Test như `house_age = -1`, `bedrooms = 0`, `bathrooms = 0` ở D1 hoặc sai lệch tương quan diện tích (`Super_Area_SqFt` vs `Carpet_Area_SqFt`) ở D2.
   - `[Placeholder — T-07]:` Bổ sung các số liệu trích trực tiếp từ `d1_top5_errors.csv` và `d2_top5_errors.csv` để minh họa từng trường hợp.

2. **Giả thuyết về yếu tố ẩn (Unobserved Heterogeneity — nêu rõ là giả thuyết):**
   - **(4) Thiếu thông tin khu vực và thuộc tính phi cấu trúc:** Các đặc tính không có mặt trong tập thuộc tính đầu vào như: hướng nhà, vị trí mặt tiền đường lớn, khoảng cách tới tiện ích xung quanh (POI), chất lượng nội thất thực tế, tình trạng pháp lý hoặc các đợt cải tạo mới chưa phản ánh vào biến `renovated`.

---

## 6.3. Triển khai ứng dụng Web Demo (`app.py`)

Ứng dụng web tương tác được xây dựng bằng **Streamlit** (`app.py`), cho phép người dùng cuối dự đoán giá bất động sản theo thời gian thực trên cả hai thị trường **King County (Mỹ - USD)** và **Indian Urban (Ấn Độ - INR Lakhs)**.

### 6.3.1. Kiến trúc hệ thống và hợp đồng kỹ thuật (`AUD-01`, `AUD-04`, `AUD-05`, `AUD-10`)

Luồng xử lý một yêu cầu dự đoán trong `app.py` gồm 5 bước chuẩn hóa:

1. **Nạp mô hình và cơ chế Cache (`@st.cache_resource`):**
   - Hàm `load_model_and_metadata(dataset_key)` ưu tiên nạp `models/d1_best_pipeline.pkl` và `models/d2_best_pipeline.pkl` kèm metadata từ `models/best_models_metadata.json` và `results/summary_comparison.csv`.
   - **Hợp đồng thang đo (`TransformedTargetRegressor`):** Mọi mô hình `.pkl` bắt buộc được bọc trong `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` để `.predict()` trả về trực tiếp giá trị trên thang gốc (USD hoặc INR Lakhs), loại bỏ hoàn toàn nguy cơ gọi `np.expm1` hai lần.
   - **Chế độ Fallback nhẹ (`Ridge Fallback`):** Nếu chưa có file `.pkl` trên máy cục bộ, hàm `build_ridge_fallback()` tự động huấn luyện nhanh pipeline `ColumnTransformer + Ridge` (`alpha = 0.01833` cho D1 và `alpha = 0.37927` cho D2) bọc trong `TransformedTargetRegressor`, không phụ thuộc `statsmodels` và hiển thị rõ nhãn `[Chế độ Fallback - Baseline]` trên thanh điều hướng.

2. **Nạp dữ liệu và dải biên an toàn (`@st.cache_data`):**
   - Hàm `load_market_data(dataset_key)` đọc `train`/`test` để xác định kiểu dữ liệu gốc (`dtypes_map`), danh sách danh mục hợp lệ (`zipcode` kiểu `int64`, `City`, `Property_Type`) và dải `min/max` phủ toàn bộ `train + test`.
   - Cách thiết lập biên này đảm bảo không xảy ra lỗi `StreamlitAPIException` khi tải các mẫu biên thực tế trong tập Test (như `house_age = -1`, `bedrooms = 0`, `bathrooms = 0.0`, `grade = 1`).

3. **Chuẩn hóa đầu vào trong `predict_single_house()`:**
   - Hàm thuần `predict_single_house(model, input_dict_or_df, feature_cols, dtypes_map)` được tách độc lập khỏi giao diện Streamlit để kiểm thử tự động bằng `pytest`.
   - Ép kiểu dữ liệu chính xác theo `dtypes_map` — đặc biệt ép `zipcode` về `int64` (tránh lỗi `str` làm `OneHotEncoder` trả về vector `0` âm thầm) và sắp xếp lại thứ tự cột theo `model.feature_names_in_` trước khi dự đoán.
   - Đầu ra được chặn không âm (`max(0.0, y_pred)`).

4. **Khoảng dự đoán ước lượng (`AUD-05`):**
   - Tính trên không gian log dựa theo `RMSLE` của mô hình trên tập Test:
     $$\text{Lower} = \max\left(0,\; \exp(\ln(1 + \hat{y}) - 1.96 \cdot \text{RMSLE}) - 1\right)$$
     $$\text{Upper} = \exp(\ln(1 + \hat{y}) + 1.96 \cdot \text{RMSLE}) - 1$$
   - Giao diện ghi chú rõ đây là **khoảng ước lượng theo sai số log trên tập Test**, không phải khoảng tin cậy kiểm chứng thống kê.

### 6.3.2. Các tính năng chính trên giao diện người dùng

- **Bộ chọn thị trường (Market Switcher):** Chuyển đổi trực tiếp giữa `King County (Mỹ - USD)` (21 đặc trưng) và `Indian Urban (Ấn Độ - INR Lakhs)` (16 đặc trưng) bằng `key` riêng biệt trong `st.session_state` để tránh xung đột trạng thái widget.
- **Tải nhà mẫu ngẫu nhiên từ tập Test (`Random Sample`):** Điền tự động toàn bộ 21 hoặc 16 trường thông số từ một dòng ngẫu nhiên trong `d1_test.csv` / `d2_test.csv` và hiển thị đối chiếu **Giá thực tế** kèm độ lệch tuyệt đối và phần trăm (`delta`).
- **Cảnh báo ràng buộc logic mềm:** Hiển thị cảnh báo `st.warning` (không chặn dự đoán) khi người dùng nhập `sqft_above + sqft_basement != sqft_living` (D1) hoặc `Carpet_Area_SqFt > Super_Area_SqFt`, `Floor_Number > Total_Floors` (D2).
- **Trực quan hóa theo ngữ cảnh thị trường:**
  - _King County:_ Bản đồ vị trí căn nhà tại `(lat, long)` bằng `plotly.express.scatter_map` (có fallback sang `st.map` khi mất kết nối mạng).
  - _Indian Urban:_ Biểu đồ histogram phân phối giá của cùng cặp `(City, Property_Type)` từ `d2_clean.csv` (được cache bằng `@st.cache_data`) kèm đường thẳng đứng đánh dấu mức giá dự đoán.

### 6.3.3. Hướng dẫn sử dụng ứng dụng

1. **Chọn thị trường bất động sản:** Trên thanh điều hướng bên trái (Sidebar), chọn `King County (Mỹ - USD)` hoặc `Indian Urban (Ấn Độ - INR Lakhs)`. Kiểm tra trạng thái mô hình đang nạp (mô hình `.pkl` tốt nhất hoặc `[Chế độ Fallback - Baseline]`) cùng các chỉ số `R²`, `RMSLE`, `MAPE (%)` tham chiếu.
2. **Tải mẫu ngẫu nhiên (`Random Sample`):** Nhấn nút **"Tải nhà mẫu ngẫu nhiên từ Test"** để điền tự động toàn bộ thông số của một căn nhà thực tế từ tập kiểm thử (`d1_test.csv` hoặc `d2_test.csv`), đồng thời hiển thị **Giá thực tế** để đối chiếu ngay với giá dự đoán.
3. **Nhập thông số thủ công:** Điều chỉnh các trường về diện tích, số phòng, năm xây dựng/tuổi nhà, chất lượng và vị trí (`zipcode`, `lat`, `long` hoặc `City`, `Property_Type`, `Locality_Type`). Chú ý các cảnh báo mềm (`st.warning`) nếu nhập tổ hợp diện tích/tầng bất hợp lý.
4. **Đọc kết quả và khoảng dự đoán:** Nhấn nút dự đoán để xem mức giá ước lượng trên thang gốc (`$ USD` hoặc `₹ Lakhs`), độ lệch so với giá thực tế (nếu dùng Random Sample), khoảng dự đoán ước lượng `exp(log1p(y_pred) ± 1.96 * RMSLE) - 1`, cùng bản đồ vị trí (D1) hoặc biểu đồ phân phối giá cùng phân khúc (D2).

### 6.3.4. Minh họa giao diện Web Demo

- `[Placeholder: ảnh chụp màn hình app.py trên thị trường King County (USD)]`
- `[Placeholder: ảnh chụp màn hình app.py trên thị trường Indian Urban (INR Lakhs)]`

---

## 6.4. Kết luận và Hướng phát triển

### 6.4.1. Tổng kết kết quả đạt được

- `[Placeholder — T-07]:` Tổng hợp kết quả toàn bộ quy trình từ tiền xử lý, xây dựng 6 nhóm mô hình, phân tích sai số đến triển khai Web Demo và bộ kiểm thử tự động (`pytest`).

### 6.4.2. Hạn chế hiện tại và Hướng phát triển

1. **Bổ sung đặc trưng không gian và tiện ích xung quanh (POI):** Tích hợp khoảng cách tới trường học, trạm giao thông, bệnh viện hoặc chỉ số kinh tế khu vực cho bộ dữ liệu King County.
2. **Mở rộng khả năng giải thích mô hình (Explainable AI):** Tích hợp giá trị SHAP cục bộ trực tiếp lên `app.py` để giải thích mức đóng góp của từng đặc trưng vào giá dự đoán của từng căn nhà.
3. **Thử nghiệm Stacking / Blending Ensemble & Đóng gói triển khai:** Kết hợp các mô hình mạnh nhất (Random Forest, Gradient Boosting, MLP) và đóng gói bằng Docker để triển khai lên Streamlit Community Cloud.

---

## Phụ lục: Danh sách rà soát cần xác nhận từ thành viên (`AUD-07` — Gửi Tuấn trước `T-07`)

Các điểm cần đối chiếu và thống nhất trong `reports/chapters/chuong_1_2_3_tuan.md` trước khi Tổng biên tập gộp Chương 1–6:

1. Đối chiếu thống kê mô tả Bộ 2 (`mean`, `std`, `max` của `Price_INR_Lakhs` và `Super_Area_SqFt`) với `data/processed/d2_clean.csv`.
2. Đối chiếu hệ số tương quan Pearson `r` giữa `Super_Area_SqFt` và `Carpet_Area_SqFt` trên `d2_clean.csv`.
3. Xác nhận xử lý giá trị `house_age == -1` (báo cáo ghi đưa về `0`, nhưng `d1_clean.csv` / `d1_train.csv` / `d1_test.csv` vẫn còn giá trị `-1`).
4. Bổ sung 3 biến `yr_built`, `house_age`, `sale_year` có `VIF = inf` vào bảng VIF của Bộ 1.
5. Bổ sung cột `RMSE` vào Bảng 3.4 và đồng bộ `Training Time (s)` giữa `common/models/linear.py` và `results/summary_comparison.csv`.
6. Xử lý chênh lệch số lượng test trong báo cáo (`95` vs thực tế) và khôi phục file `tests/test_reproducibility.py` (hiện đang 0 bytes).
7. Xóa toàn bộ đường dẫn cục bộ `D:\Desktop\...` trong `reports/chapters/chuong_1_2_3_tuan.md` và `DATA_README.md`.
