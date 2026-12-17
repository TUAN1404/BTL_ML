# Hướng dẫn Bàn giao & Đồng bộ Nhóm (Handoff Guide)

Tài liệu này tổng hợp các chuẩn giao tiếp kỹ thuật (interface contract), danh sách tệp cần đồng bộ và các điểm rà soát dữ liệu/báo cáo trước khi chạy nghiệm thu End-to-End và gộp báo cáo cuối cùng.

---

## 1. Phân công tệp đẩy lên Git Repository

| Thành viên | Tệp mã nguồn & kết quả cần có trên repo | Chương báo cáo |
| :--- | :--- | :--- |
| **Tuấn** | `d1/`, `d2/`, `data/processed/*.csv`, `common/models/linear.py`, `results/baseline_linear_results.csv`, `tests/` | `reports/chapters/chuong_1_2_3_tuan.md` |
| **Dũng** | `common/models/trees.py`, `common/plots.py`, `results/tree_models_results.csv`, `results/figures/*.png` | `reports/chapters/chuong_4_dung.md` |
| **Tùng** | `common/models/neural_boost.py`, `common/pipeline.py` (nếu dùng chung) | `reports/chapters/chuong_5_tung.md` |
| **Hùng** | `main.py`, `app.py`, `scripts/error_analysis.py`, `scripts/fill_chuong6.py`, `scripts/build_report.py`, `scripts/e2e_check.py`, `scripts/demo_check.py`, `results/summary_comparison.csv`, `results/d*_top5_errors.csv`, `results/d*_segment_errors.csv`, `models/best_models_metadata.json` | `reports/chapters/chuong_6_hung.md` & `reports/BAO_CAO_TONG_HOP.md` |

> **Lưu ý về file mô hình (`.pkl`):** Thư mục `models/*.pkl` được cấu hình bỏ qua trong `.gitignore` nhằm tránh đẩy tệp nhị phân dung lượng lớn lên Git. Để tái tạo đầy đủ `models/d1_best_pipeline.pkl` và `models/d2_best_pipeline.pkl` trên máy cục bộ, chạy:
> ```powershell
> .\.venv\Scripts\python.exe main.py --save-best-models
> ```
> *(Hoặc dùng `--only-available --save-best-models` khi chạy trước với các mô hình hiện có.)*

---

## 2. Hợp đồng Interface cho `common/models/neural_boost.py` (Gửi Tùng)

Để `main.py` tự động phát hiện, huấn luyện và xuất kết quả đồng bộ với nhóm Baseline và Tree-based:

1. **Tên hàm huấn luyện:** `train_and_eval_neural_boost_models` (hoặc `train_and_eval_advanced_models` / `train_and_eval_neural_boost`).
2. **Chữ ký hàm (7 tham số chuẩn):**
   ```python
   def train_and_eval_neural_boost_models(
       df_train, df_test, num_cols, cat_cols, ord_dict, target_col, dataset_name
   ):
   ```
   Trong đó `dataset_name` được truyền là `"King County (USD)"` hoặc `"Indian Urban (Lakhs)"`.
3. **Giá trị trả về:** Tuple 2 phần tử `(results_df, trained_pipelines)`:
   - `results_df`: `pd.DataFrame` có đủ **8 cột bắt buộc**:
     `Dataset`, `Model`, `R2`, `RMSE`, `RMSLE`, `MAE`, `MAPE (%)`, `Training Time (s)`.
     - `MAPE (%)` tính theo đơn vị phần trăm (đã nhân `100.0`, khớp `common/metrics.py`).
     - `Training Time (s)` đo riêng thời gian huấn luyện cho từng mô hình (giây).
     - Các cột tùy chọn khuyến khích nếu có: `CV R2 (mean)`, `CV RMSLE (mean)`.
   - `trained_pipelines`: `dict[str, Pipeline | TransformedTargetRegressor]` ánh xạ tên mô hình (`Model`) tới pipeline đã `fit`.
4. **Hợp đồng thang đo (`TransformedTargetRegressor`):**
   - Khuyến nghị bọc mỗi pipeline trong `TransformedTargetRegressor(regressor=..., func=np.log1p, inverse_func=np.expm1)` để `.predict(X)` trả về trực tiếp **giá trị trên thang gốc** (USD hoặc INR Lakhs).
   - Nếu trả về `Pipeline` fit trên `np.log1p(y)`, `main.py` sẽ tự động bọc qua `ensure_target_scale_contract()`, tuy nhiên cần đảm bảo các bước bên trong `Pipeline` tương thích `sklearn.base.clone()` (ví dụ không gắn tham số động phụ thuộc dữ liệu ngoài `fit`).

---

## 3. Danh sách rà soát cần đối chiếu cho Chương 1–3 & Bộ test (Gửi Tuấn)

Nhằm đảm bảo tính nhất quán tuyệt đối giữa dữ liệu thực tế (`data/processed/`), bộ kiểm thử (`tests/`) và văn bản báo cáo trước khi gộp Chương 1–6:

1. **Thống kê mô tả Bộ 2:** Đối chiếu lại `mean`, `std`, `max` của `Price_INR_Lakhs` và `Super_Area_SqFt` trong `reports/chapters/chuong_1_2_3_tuan.md` với `data/processed/d2_clean.csv`.
2. **Hệ số tương quan Bộ 2:** Đối chiếu hệ số tương quan Pearson `r` giữa `Super_Area_SqFt` và `Carpet_Area_SqFt` trên `data/processed/d2_clean.csv`.
3. **Giá trị `house_age == -1` ở Bộ 1:** Văn bản ghi đã đưa các bản ghi âm về `0`, nhưng `d1_clean.csv` / `d1_train.csv` / `d1_test.csv` hiện vẫn giữ giá trị `-1` — cần thống nhất cách diễn đạt trong báo cáo khớp với dữ liệu thực tế.
4. **Bảng VIF Bộ 1:** Bổ sung 3 biến `yr_built`, `house_age`, `sale_year` (có `VIF = inf` do quan hệ tuyến tính chính xác `house_age = sale_year - yr_built`) vào bảng phân tích đa cộng tuyến.
5. **Bảng 3.4 (Kết quả Baseline):** Bổ sung cột `RMSE` và đồng bộ `Training Time (s)` (nếu bổ sung đo thời gian trong `common/models/linear.py`).
6. **Số lượng test & `tests/test_reproducibility.py`:** Thống nhất số lượng test thực tế trong báo cáo (`94` vs `95`) và kiểm tra lại tệp `tests/test_reproducibility.py` (hiện đang có dung lượng `0 bytes`).
7. **Đường dẫn cục bộ:** Xóa các liên kết dạng `file:///d:/Desktop/...` trong `reports/chapters/chuong_1_2_3_tuan.md` và `DATA_README.md`, thay bằng đường dẫn tương đối trong repo.
8. **Tương thích `pandas 3.x` trong `tests/test_config.py`:** Cập nhật `test_d2_data_types_compliance` dùng `pd.api.types.is_string_dtype` (hoặc chấp nhận `StringDtype` bên cạnh `object`) để tương thích `pandas >= 3.0`.

---

## 4. Quy trình chạy sau khi cả nhóm hoàn tất commit

Khi Tùng và Tuấn đẩy đủ các tệp trên lên nhánh `main`, chạy tuần tự các lệnh sau để cập nhật toàn bộ kết quả, Chương 6 và kiểm chứng hệ thống:

```powershell
.\.venv\Scripts\python.exe scripts\e2e_check.py
.\.venv\Scripts\python.exe scripts\fill_chuong6.py
.\.venv\Scripts\python.exe scripts\build_report.py
.\.venv\Scripts\python.exe scripts\demo_check.py
```

> **Ghi chú:**
> - Nếu chạy `scripts\e2e_check.py` trong môi trường không mở được cổng localhost, có thể dùng cờ `--skip-smoke` (sẽ ghi rõ `SKIPPED`, không tính là `PASS`) rồi chạy thủ công `.\.venv\Scripts\python.exe -m streamlit run app.py`.
> - Để `scripts\build_report.py` xuất thêm định dạng `.docx` bên cạnh `.md`, cài đặt gói tùy chọn `python-docx` (`.\.venv\Scripts\python.exe -m pip install python-docx`) hoặc `pandoc` (`winget install JohnMacFarlane.Pandoc`).
