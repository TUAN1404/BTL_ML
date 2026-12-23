# PHỤ LỤC THỰC NGHIỆM CẢI TIẾN CHUYÊN SÂU (ABLATION, STACKING & QUANTILE)

Các thí nghiệm dưới đây được thực thi độc lập qua kịch bản `scripts/run_improvements.py` trên chính 4 tệp dữ liệu đã chốt (`data/processed/d1_train.csv`, `d1_test.csv`, `d2_train.csv`, `d2_test.csv`), không làm thay đổi dữ liệu gốc của nhóm.

---

## A.1. Thực nghiệm đối chứng: Không biến đổi Log vs Có biến đổi `log1p(y)`

Bảng kết quả chạy mô hình Ridge (với cùng siêu tham số $\alpha^*$ tối ưu) trên thang đo gốc và thang đo logarit (nguồn: `results/improvements_log_ablation.csv`):

| Bộ dữ liệu | Cấu hình | Test $R^2$ | Test RMSE | Test RMSLE | Test MAPE (%) | Số dự đoán giá âm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **King County (USD)** | Ridge (Không Log) | $0.8129$ | $\$161,141.60$ | $0.8090$ | $20.30\%$ | **16 căn** |
| **King County (USD)** | **Ridge (Có `log1p`)** | **$0.8717$** | **$\$133,409.32$** | **$0.1855$** | **$13.84\%$** | **0 căn** |
| **Indian Urban (Lakhs)** | Ridge (Không Log) | $0.6337$ | $90.95$ | $1.1339$ | $60.93\%$ | **1,521 căn** |
| **Indian Urban (Lakhs)** | **Ridge (Có `log1p`)** | **$0.7261$** | **$78.65$** | **$0.3154$** | **$25.97\%$** | **0 căn** |

**Nhận xét:** Phép biến đổi $\ln(1+y)$ giúp cải thiện $R^2$ thêm **$+5.88\%$** ở King County và **$+9.24\%$** ở Indian Urban, giảm MAPE hơn một nửa ở bộ Ấn Độ ($60.93\% \rightarrow 25.97\%$) và triệt tiêu hoàn toàn hiện tượng dự đoán ra giá nhà âm ($16 \rightarrow 0$ ở Mỹ; $1,521 \rightarrow 0$ ở Ấn Độ).

---

## A.2. Thực nghiệm Feature Engineering (Đặc trưng không gian & tương quan hàng xóm)

Nhóm bổ sung 6 đặc trưng mới cho King County (`dist_seattle_km`, `dist_bellevue_km`, `living_vs_neighbors`, `lot_vs_neighbors`, `building_density`, `bath_per_bed`) và 4 đặc trưng tỉ lệ cho Indian Urban (`carpet_ratio`, `floor_ratio`, `area_per_bhk`, `metro_city_ratio`), đối chiếu bằng `HistGradientBoostingRegressor` (nguồn: `results/improvements_fe_ablation.csv`):

| Bộ dữ liệu | Cấu hình | Test $R^2$ | Test RMSE | Test RMSLE | Test MAE | Test MAPE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **King County (USD)** | HistGB — Trước FE (Gốc) | **$0.9158$** | **$\$108,060.92$** | $0.1625$ | $\$62,591.08$ | $11.77\%$ |
| **King County (USD)** | HistGB — Sau FE (+6 đặc trưng) | $0.9120$ | $\$110,483.40$ | **$0.1619$** | **$\$62,264.85$** | **$11.69\%$** |
| **Indian Urban (Lakhs)** | HistGB — Trước FE (Gốc) | $0.7607$ | $73.51$ | $0.2932$ | $32.60$ | $23.80\%$ |
| **Indian Urban (Lakhs)** | HistGB — Sau FE (+4 đặc trưng) | $0.7603$ | $73.58$ | $0.2932$ | $32.62$ | $23.81\%$ |

**Nhận xét:**
* Ở King County, bộ đặc trưng không gian & so sánh hàng xóm giúp cải thiện các chỉ số sai số tương đối (`RMSLE`: $0.1625 \rightarrow 0.1619$, `MAE`: $\$62,591 \rightarrow \$62,265$, `MAPE`: $11.77\% \rightarrow 11.69\%$).
* Ở Indian Urban, hiệu năng gần như không đổi ($R^2 \approx 0.760$, $\text{RMSLE} = 0.2932$), củng cố kết luận rằng thị trường Ấn Độ đã chạm trần thông tin của bộ dữ liệu hiện tại do thiếu tọa độ vị trí chi tiết.

---

## A.3. Kết hợp đa mô hình bằng Stacking Ensemble

Xây dựng `StackingRegressor` kết hợp 4 họ mô hình khác bản chất (**Ridge + Random Forest + Extra Trees + HistGradientBoosting**) với meta-learner `RidgeCV` trên thang $\ln(1+y)$ (nguồn: `results/improvements_stacking.csv`):

| Bộ dữ liệu | Mô hình Stacking | Test $R^2$ | Test RMSE | Test RMSLE | Test MAE | Test MAPE (%) | Training Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **King County (USD)** | **Stacking (Gốc)** | **$0.9168$** | **$\$107,419.28$** | $0.1622$ | $\$62,300.29$ | $11.76\%$ | $97.15\text{s}$ |
| **King County (USD)** | Stacking (+FE) | $0.9147$ | $\$108,817.03$ | **$0.1610$** | **$\$61,797.89$** | **$11.64\%$** | $86.65\text{s}$ |
| **Indian Urban (Lakhs)** | **Stacking (Gốc)** | **$0.7639$** | **$73.03$** | **$0.2927$** | **$32.55$** | $23.78\%$ | $67.86\text{s}$ |
| **Indian Urban (Lakhs)** | Stacking (+FE) | $0.7638$ | $73.04$ | $0.2928$ | $32.55$ | $23.79\%$ | $65.50\text{s}$ |

**Nhận xét:** `Stacking (Gốc)` thiết lập kỷ lục mới về $R^2$ và RMSE trên **cả hai bộ dữ liệu** (**$R^2 = 0.9168$** ở King County, vượt XGBoost $0.9133$; và **$R^2 = 0.7639$, $\text{MAE} = 32.55$** ở Indian Urban, vượt cả MLP và LightGBM), dù đánh đổi bằng thời gian huấn luyện cao hơn ($67\text{s}–97\text{s}$).

---

## A.4. Dự đoán khoảng giá bằng Quantile Regression (10% – 50% – 90%) & Learning Curves

Huấn luyện 3 mô hình phân vị `HistGradientBoostingRegressor(loss="quantile")` ở các mức $q \in \{0.10, 0.50, 0.90\}$ để ước lượng khoảng giá sàn – trung vị – trần có kiểm chứng độ bao phủ thực tế (nguồn: `results/improvements_quantile.csv`):

| Bộ dữ liệu | Mục tiêu bao phủ | Độ bao phủ thực tế (Test) | Median $R^2$ | Median RMSLE | Độ rộng khoảng TB | Độ rộng tương đối (% Median) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **King County (USD)** | $80.0\%$ | **$72.95\%$** | $0.9100$ | $0.1654$ | $\$186,259.06$ | **$33.00\%$** |
| **Indian Urban (Lakhs)** | $80.0\%$ | **$77.64\%$** | $0.7582$ | $0.2954$ | $88.73\text{ L}$ | **$66.17\%$** |

* Biểu đồ khoảng giá phân vị: `results/figures/quantile_intervals_d1_d2.png`
* Biểu đồ Learning Curves (phân tích Bias/Variance): `results/figures/learning_curves_d1_d2.png`

**Nhận xét:** Khoảng dự đoán thực nghiệm đạt độ bao phủ gần mức kỳ vọng ($73.0\%$ ở Mỹ và $77.6\%$ ở Ấn Độ), đồng thời phản ánh định lượng mức độ bất định: biên độ giá tại Ấn Độ ($66.2\%$ giá trung vị) rộng gấp đôi King County ($33.0\%$), nhất quán hoàn toàn với chênh lệch MAPE giữa hai thị trường.
