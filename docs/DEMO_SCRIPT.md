# Kịch bản Demo Bảo vệ Đồ án (5–7 phút)

**Mục tiêu:** Trình diễn mượt mà ứng dụng Streamlit Web Demo (`app.py`) trên cả 2 thị trường bất động sản, chứng minh tính đúng đắn về thang đo giá trị gốc, khoảng dự đoán và khả năng phân tích sai số.

---

## 1. Chuẩn bị trước khi lên trình bày (Pre-flight)

Chạy kiểm tra nhanh trên máy trình chiếu trước giờ bảo vệ:

```powershell
.\.venv\Scripts\python.exe scripts\demo_check.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Xác nhận trước khi bắt đầu:
- Trình duyệt mở tại `http://localhost:8501`.
- Sidebar **không** hiển thị nhãn `[Chế độ Fallback - Baseline]` (đang nạp trực tiếp `.pkl` tốt nhất):
  - **King County (d1):** `XGBoost (Tuned)` — `R² = 0.9133`, `RMSLE = 0.1599`, `MAPE = 11.44%`.
  - **Indian Urban (d2):** `LightGBM (Tuned)` — `R² = 0.7619`, `RMSLE = 0.2927`, `MAPE = 23.79%`.

---

## 2. Kịch bản trình diễn chi tiết (5–7 phút)

### Phút 0:00 – 1:00 | Giới thiệu tổng quan & Kiến trúc hệ thống
- Mở giao diện chính của `app.py`.
- Giới thiệu nhanh cấu trúc 2 thị trường trên Sidebar: **King County (Mỹ - USD)** (21 đặc trưng) và **Indian Urban (Ấn Độ - INR Lakhs)** (16 đặc trưng).
- Chỉ vào phần **Trạng thái mô hình** trên Sidebar: nêu rõ hệ thống nạp pipeline `.pkl` tốt nhất đã bọc `TransformedTargetRegressor(log1p/expm1)` (`XGBoost (Tuned)` cho d1, `LightGBM (Tuned)` cho d2) cùng các chỉ số đánh giá `R²`, `RMSLE`, `MAPE (%)` đọc từ `results/summary_comparison.csv`.

### Phút 1:00 – 3:00 | Demo Thị trường 1: King County (USD) — `XGBoost (Tuned)`
1. Chọn thị trường `King County (Mỹ - USD)`.
2. Nhấn nút **"Tải nhà mẫu ngẫu nhiên từ Test"** (`Random Sample`) để điền tự động 21 trường thông số từ `d1_test.csv`.
3. Nhấn dự đoán và chỉ rõ 3 thông tin trên màn hình:
   - **Giá dự đoán (USD)** trên thang gốc.
   - **Giá thực tế** và độ lệch (`delta`, `%`).
   - **Khoảng dự đoán ước lượng (~95% theo `RMSLE = 0.1599` trên tập Test)**: giải thích công thức $\exp(\ln(1 + \hat{y}) \pm 1.96 \cdot \text{RMSLE}) - 1$ giúp khoảng luôn không âm.
4. Cuộn xuống phần **Bản đồ vị trí**: chỉ vị trí căn nhà theo `(lat, long)` và giải thích vai trò của biến không gian trong mô hình.
5. *(Tùy chọn)* Thử chỉnh tăng `sqft_living` hoặc `grade` để minh họa phản ứng tức thời của mô hình.

### Phút 3:00 – 4:30 | Demo Thị trường 2: Indian Urban (INR Lakhs) — `LightGBM (Tuned)`
1. Chuyển Market Switcher trên Sidebar sang `Indian Urban (Ấn Độ - INR Lakhs)` (lưu ý giao diện đổi mượt mà sang 16 đặc trưng, không lỗi state).
2. Nhấn **Random Sample** để tải 1 căn hộ/nhà từ `d2_test.csv`.
3. Đọc kết quả dự đoán (đơn vị `₹ Lakhs`), độ lệch với giá thực tế và khoảng dự đoán (dùng `RMSLE = 0.2927`).
4. Chỉ vào **Biểu đồ phân phối giá cùng phân khúc `(City, Property_Type)`** (histogram từ `d2_clean.csv` có đường dọc đánh dấu `y_pred`) để minh họa vị trí mức giá dự đoán so với thị trường.

### Phút 4:30 – 6:00 | Tổng hợp đối sánh & Phân tích sai số (Error Analysis)
- Mở nhanh bảng đối sánh trong `results/summary_comparison.csv` (hoặc Chương 6): nêu mô hình tốt nhất trên từng bộ dữ liệu (`XGBoost (Tuned)` cho d1, `LightGBM (Tuned)` cho d2), đánh đổi giữa `RMSLE` / `R²` và `Training Time (s)`.
- Trình bày ngắn gọn Top 5 căn nhà sai số lớn nhất (`results/d1_top5_errors.csv`, `results/d2_top5_errors.csv`) và 4 nhóm nguyên nhân: diện tích dị biệt, phân khúc siêu sang (Q4), giá trị biên/nhập liệu (`house_age = -1`), và yếu tố ẩn chưa có trong bảng dữ liệu.

### Bảng mẫu Test tham chiếu cho Demo (đo từ `.pkl` thực tế)
| Thị trường | Loại mẫu | `test_row_index` | Giá thật (`y_true`) | Giá dự đoán (`y_pred`) | Sai số (`Pct_Error` / `Abs_Error`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **King County (d1)** | Dự đoán tốt | `559` | `405,000.00 USD` | `404,998.88 USD` | `0.0003%` (`1.12 USD`) |
| **King County (d1)** | Dự đoán tốt | `3598` | `400,000.00 USD` | `399,991.63 USD` | `0.0021%` (`8.38 USD`) |
| **King County (d1)** | Top 5 sai số | `4214` | `900,000.00 USD` | `2,718,613.25 USD` | `202.07%` (`1,818,613.25 USD`) |
| **Indian Urban (d2)** | Dự đoán tốt | `5844` | `73.72 Lakhs` | `73.72 Lakhs` | `0.0009%` (`0.0006 Lakhs`) |
| **Indian Urban (d2)** | Dự đoán tốt | `9771` | `79.99 Lakhs` | `79.99 Lakhs` | `0.0027%` (`0.0021 Lakhs`) |
| **Indian Urban (d2)** | Top 5 sai số | `8030` | `3,334.92 Lakhs` | `845.98 Lakhs` | `74.63%` (`2,488.94 Lakhs`) |

---

## 3. Phương án dự phòng sự cố (Contingency Plan)

| Tình huống sự cố | Cơ chế tự động trong `app.py` | Cách xử lý khi trình bày |
| :--- | :--- | :--- |
| **Mất kết nối Internet tại phòng bảo vệ** | `plotly.express.scatter_map` cần tải tile bản đồ online; nếu lỗi/mất mạng, `app.py` tự động chuyển sang `st.map` fallback hoặc hiển thị tọa độ `(lat, long)`. | Giải thích ngắn gọn cơ chế fallback bản đồ đã được thiết kế sẵn, sau đó tiếp tục demo phần biểu đồ phân phối của Bộ 2 (`d2_clean.csv` chạy hoàn toàn offline). |
| **Thiếu file `models/*.pkl` trên máy trình chiếu** | `app.py` tự động kích hoạt `build_ridge_fallback()` (Ridge bọc `TransformedTargetRegressor`) và gắn nhãn `[Chế độ Fallback - Baseline]`. | Nếu có thời gian trước giờ G, chạy `.\.venv\Scripts\python.exe main.py --save-best-models` để tái tạo `.pkl`. Nếu đang trình bày, giải thích cơ chế Graceful Degradation bằng Ridge fallback để hệ thống không bị sập. |
| **Nhập tay thông số bất hợp lý** | Hiện cảnh báo mềm `st.warning` (ví dụ `Carpet_Area_SqFt > Super_Area_SqFt`) nhưng không làm crash ứng dụng. | Có thể chủ động minh họa nhanh 1 lần để ghi điểm về kiểm soát chất lượng đầu vào. |
