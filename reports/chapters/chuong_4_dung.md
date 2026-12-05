# NỘI DUNG BÁO CÁO BÀI TẬP LỚN: CHƯƠNG 4
**Đề tài:** Dự đoán giá bất động sản (House Price Prediction)  
**Môn học:** Học máy (Machine Learning) - Học viện Công nghệ Bưu chính Viễn thông (PTIT)  
**Thành viên phụ trách:** Dũng (Tree Models & Visualization Lead)  

---

# CHƯƠNG 4: NHÓM MÔ HÌNH DỰA TRÊN CÂY (TREE-BASED MODELS)

Các mô hình hồi quy tuyến tính ở Chương 3 (OLS, Ridge, Lasso) đã thiết lập mốc cơ sở vững chắc ($R^2_{\text{Test}} = 0.8717$ trên King County và $0.7263$ trên Indian Urban), song vẫn bị ràng buộc bởi giả định cộng tính tuyến tính giữa đặc trưng và $\ln(1+y)$. Trên thực tế thị trường bất động sản, giá nhà chịu chi phối mạnh bởi các **tương tác phi tuyến và hiệu ứng ngưỡng** (ví dụ: cùng một mức tăng diện tích ở trung tâm Mumbai hay khu ven hồ Washington có tác động giá hoàn toàn khác so với vùng ngoại ô). Chương 4 trình bày việc xây dựng, tinh chỉnh và phân tích chuyên sâu hai thuật toán phi tham số dựa trên cây là **Decision Tree Regressor** và **Random Forest Regressor** (triển khai tại `common/models/trees.py`), cùng bộ thư viện trực quan hóa dùng chung (`common/plots.py`).

---

## 4.1. Thuật toán Cây quyết định hồi quy (Decision Tree Regressor - CART)

### 4.1.1. Cơ sở toán học và Cơ chế phân nhánh đệ quy
Thuật toán CART (Classification and Regression Trees) chia đệ quy không gian đặc trưng $p$ chiều thành $M$ vùng hình chữ nhật rời nhau $R_1, R_2, \dots, R_M$ thông qua các phép cắt nhị phân theo từng biến đặc trưng $j$ và ngưỡng $s$:
$$R_1(j, s) = \{X \mid X_j \le s\}, \quad R_2(j, s) = \{X \mid X_j > s\}$$

Trên không gian biến mục tiêu đã biến đổi logarit $z = \ln(1 + y)$, tại mỗi bước phân nhánh, thuật toán tìm cặp $(j^*, s^*)$ cực tiểu hóa tổng sai số bình phương (tiêu chuẩn `squared_error` / MSE) của hai nút con:
$$(j^*, s^*) = \arg\min_{j, s} \left[ \sum_{i : x_i \in R_1(j, s)} (z_i - \bar{z}_{R_1})^2 + \sum_{i : x_i \in R_2(j, s)} (z_i - \bar{z}_{R_2})^2 \right]$$
Trong đó, giá trị dự đoán tại mỗi nút lá $R_m$ là trung bình cộng của các mẫu huấn luyện rơi vào vùng đó:
$$\hat{z}_m = \frac{1}{|R_m|} \sum_{i : x_i \in R_m} z_i \implies \hat{y}_m = \exp(\hat{z}_m) - 1$$

Bên cạnh tiêu chuẩn `squared_error`, thực nghiệm cũng khảo sát tiêu chuẩn `friedman_mse` (cải tiến của Friedman đánh giá độ giảm sai số có trọng số kích thước hai nhánh con). Khác với nhóm mô hình tuyến tính, mô hình cây **bất biến với phép biến đổi đơn điệu** của biến số (không yêu cầu `StandardScaler`), đồng thời tự động nắm bắt tương tác bậc cao giữa các đặc trưng và không bị suy biến ma trận trước hiện tượng đa cộng tuyến (`sqft_living = sqft_above + sqft_basement` hay `Super_Area_SqFt` vs `Carpet_Area_SqFt`).

### 4.1.2. Trực quan hóa cơ chế phân nhánh với Cây quyết định nông (`max_depth = 3`)
Để quan sát rõ cách cây quyết định chia cắt không gian đặc trưng theo đơn vị thực tế, nhóm huấn luyện hai cây nông có `max_depth = 3` (tối đa $2^3 = 8$ nút lá) trên tập Train của cả hai thị trường:

* **Bộ 1 (King County - Hoa Kỳ):**
  * **Nút gốc (Depth 0):** Phân chia theo phẩm cấp công trình `grade <= 8.5` (tách $13,924$ căn phổ thông/trung cấp với giá log trung bình $12.90 \approx \$400,300$ khỏi $3,367$ căn cao cấp có giá log trung bình $13.656 \approx \$852,600$).
  * **Tầng 1 (Depth 1):** Với nhóm phổ thông (`grade <= 8.5`), cây lập tức phân ranh giới địa lý theo vĩ độ `lat <= 47.533` (tách khu vực Nam King County và Bắc Seattle/hồ Washington). Với nhóm cao cấp (`grade > 8.5`), cây tách theo diện tích `sqft_living <= 3,756.5 sqft`.
  * **Tầng 2 (Depth 2):** Nhóm biệt thự diện tích lớn (`grade > 8.5` và `sqft_living > 3,756.5`) tiếp tục được chia theo kinh độ `long <= -122.188`, tách nhóm siêu biệt thự bờ Tây/trung tâm hồ Washington ($339$ căn, giá dự đoán $\exp(14.297)-1 \approx \$1.62\text{ triệu}$) với nhóm phía Đông ($448$ căn, $\approx \$1.08\text{ triệu}$).

![Cây quyết định nông King County](../../results/figures/d1_shallow_tree_depth3.png)

* **Bộ 2 (Indian Urban - Ấn Độ):**
  * **Nút gốc (Depth 0):** Tách theo tổng diện tích xây dựng `Super_Area_SqFt <= 1,370.40 sqft` ($35,624$ căn nhỏ/vừa vs $28,349$ căn lớn).
  * **Tầng 1 (Depth 1):** Nhánh nhà nhỏ tiếp tục phân tầng diện tích tại ngưỡng `870.46 sqft`; nhánh nhà lớn phân tách trực tiếp theo phân khúc khu vực `Locality_Type <= 1.5` (tách nhóm `Affordable/Mid-Range` khỏi phân khúc `Premium = 2`).
  * **Tầng 2 (Depth 2):** Cả 4 nhánh đều hội tụ về cùng một điều kiện vị trí cốt lõi là `City_Mumbai <= 0.5`, khẳng định mức chênh lệch mặt bằng giá áp đảo của siêu đô thị Mumbai so với 9 thành phố còn lại. Kết quả tạo nên dải giá phân tầng rõ rệt từ $36.9\text{ Lakhs}$ (căn nhỏ $\le 870\text{ sqft}$, ngoài Mumbai) đến $594.9\text{ Lakhs}$ (căn lớn $> 1,370\text{ sqft}$, khu `Premium` tại Mumbai).

![Cây quyết định nông Indian Urban](../../results/figures/d2_shallow_tree_depth3.png)

---

### 4.1.3. Phân tích hiện tượng Quá khớp (Overfitting) khi tăng độ sâu `max_depth`
Nhược điểm chí mạng của một cây quyết định đơn lẻ là **phương sai rất cao (High Variance)** và xu hướng **quá khớp nghiêm trọng (Severe Overfitting)** khi để cây phát triển tự do không kiểm soát. Nhóm tiến hành khảo sát đường cong học theo 11 mức độ sâu `max_depth` $\in \{2, 4, 6, 8, 10, 12, 14, 16, 20, 25, \text{None}\}$. Theo đúng nguyên tắc chống rò rỉ dữ liệu, độ sâu tối ưu được lựa chọn hoàn toàn dựa trên **5-Fold Cross-Validation trên tập Train**; đường Test chỉ được vẽ đi kèm để minh họa khả năng tổng quát hóa.

**Bảng 4.1: Khảo sát độ sâu cây (`max_depth`) và hiện tượng Quá khớp trên 2 bộ dữ liệu**

| `max_depth` | King County: Số lá | King County: Train $R^2$ | King County: 5-Fold CV $R^2$ | King County: Test $R^2$ | Indian Urban: Số lá | Indian Urban: Train $R^2$ | Indian Urban: 5-Fold CV $R^2$ | Indian Urban: Test $R^2$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2` | $4$ | $0.4722$ | $0.4423$ | $0.4886$ | $4$ | $0.3342$ | $0.3337$ | $0.3180$ |
| `4` | $16$ | $0.6421$ | $0.6346$ | $0.6453$ | $16$ | $0.6556$ | $0.6541$ | $0.6244$ |
| `6` | $64$ | $0.7910$ | $0.7378$ | $0.7462$ | $64$ | $0.7296$ | $0.7220$ | $0.6940$ |
| `8` | $237$ | $0.8611$ | $0.7773$ | $0.7717$ | $252$ | $0.7785$ | **$0.7362$** | **$0.7006$** |
| `10` | $745$ | $0.9073$ | **$0.7817$** | $0.7889$ | $932$ | $0.8232$ | $0.7096$ | $0.6789$ |
| `12` | $1,944$ | $0.9442$ | $0.7757$ | $0.7890$ | $2,940$ | $0.8727$ | $0.6770$ | $0.6464$ |
| `16` | $6,770$ | $0.9845$ | $0.7465$ | $0.7754$ | $14,377$ | $0.9422$ | $0.5892$ | $0.5808$ |
| `20` | $12,417$ | $0.9967$ | $0.7418$ | $0.7780$ | $34,172$ | $0.9814$ | $0.5627$ | $0.5493$ |
| `None` *(Tự do)* | **$16,855$** *(depth 40)* | **$1.0000$** | **$0.7447$** | **$0.7745$** | **$63,939$** *(depth 38)* | **$1.0000$** | **$0.5323$** | **$0.5532$** |

**Phân tích ba vùng hành vi điển hình của đường cong Overfitting:**
1. **Vùng Dưới khớp (Underfitting, `max_depth` $\le 4$):** Cây quá nông ($4$ đến $16$ lá), độ chệch (Bias) rất lớn nên cả $R^2_{\text{Train}}$ lẫn $R^2_{\text{CV}}$ đều thấp ($0.33 - 0.65$).
2. **Vùng Cân bằng tối ưu (Sweet Spot):** Đạt đỉnh CV $R^2$ tại `max_depth = 10` ở King County ($0.7817$) và `max_depth = 8` ở Indian Urban ($0.7362$). Tại đây mô hình nắm bắt được cấu trúc phi tuyến chính mà chưa học thuộc nhiễu.
3. **Vùng Quá khớp nghiêm trọng (Severe Overfitting, `max_depth` $\ge 12 \rightarrow \text{None}$):**
   * Khi bỏ giới hạn độ sâu (`max_depth = None`), cây trên King County mọc sâu tới $40$ tầng với **$16,855$ nút lá trên tổng số $17,291$ mẫu train** (trung bình chỉ $1.03$ căn nhà/lá); cây trên Indian Urban mọc $38$ tầng với **$63,939$ nút lá trên $63,973$ mẫu train** (gần như mỗi căn nhà một nút lá riêng!).
   * Hệ quả: $R^2_{\text{Train}}$ chạm tuyệt đối **$1.0000$** ($\text{Train RMSLE} = 0.0000$), nhưng mô hình hoàn toàn "học vẹt" nhiễu thị trường. Trên Indian Urban, $R^2_{\text{CV}}$ rơi tự do từ $0.7362$ xuống chỉ còn **$0.5323$** (khoảng cách quá khớp $\Delta R^2 = R^2_{\text{Train}} - R^2_{\text{CV}} = 0.4677$), còn Test RMSLE phình to từ $0.3497$ lên **$0.4302$**.

![Đường cong Overfitting King County](../../results/figures/d1_overfitting_curve.png)

![Đường cong Overfitting Indian Urban](../../results/figures/d2_overfitting_curve.png)

---

### 4.1.4. Tinh chỉnh siêu tham số Decision Tree bằng 5-Fold `GridSearchCV`
Để kiểm soát quá khớp hiệu quả hơn việc chỉ cắt cứng `max_depth`, nhóm kết hợp cắt tỉa sớm (Pre-pruning) thông qua `GridSearchCV` (5-Fold CV, tối ưu trực tiếp chỉ số `neg_root_mean_squared_error` trên $\ln(1+y)$ — tương đương cực tiểu hóa **RMSLE**) trên $6 \times 3 \times 4 \times 2 = 144$ tổ hợp:
* `max_depth`: `[8, 10, 12, 15, 18, 22]`
* `min_samples_split`: `[5, 15, 30]`
* `min_samples_leaf`: `[2, 5, 10, 20]`
* `criterion`: `["squared_error", "friedman_mse"]`

**Kết quả tinh chỉnh siêu tham số tối ưu:**
* **King County:** `criterion='squared_error'`, `max_depth=15`, `min_samples_leaf=20`, `min_samples_split=5`.
  * Ràng buộc `min_samples_leaf=20` buộc mỗi nút lá phải chứa tối thiểu $20$ giao dịch, cắt giảm cấu trúc cây từ $16,855$ lá xuống chỉ còn **$639$ lá** (giảm $96.2\%$).
  * Khoảng cách quá khớp $R^2_{\text{Train}} - R^2_{\text{CV}}$ thu hẹp mạnh từ $0.2553$ xuống còn **$0.0574$**; Test $R^2$ tăng từ $0.7745 \rightarrow 0.7871$, Test RMSLE giảm từ $0.2497 \rightarrow 0.2206$ và MAE giảm $\$7,633$.
* **Indian Urban:** `criterion='squared_error'`, `max_depth=12`, `min_samples_leaf=20`, `min_samples_split=5`.
  * Số nút lá giảm mạnh từ $63,939$ lá xuống còn **$1,058$ lá** (giảm $98.3\%$).
  * Khoảng cách quá khớp giảm từ $0.4677$ xuống chỉ còn **$0.0363$**; Test $R^2$ nhảy vọt **$+0.1854$** từ $0.5532 \rightarrow 0.7386$, Test RMSLE giảm sâu từ $0.4302 \rightarrow 0.3188$ và Test MAE giảm từ $48.00 \rightarrow 35.33\text{ Lakhs}$ — **thậm chí một cây quyết định đơn lẻ sau khi tinh chỉnh đã vượt qua cả 3 mô hình Baseline tuyến tính ở Chương 3 về Test $R^2$ ($0.7386$ vs $0.7263$) và Test MAE ($35.33$ vs $35.54\text{ Lakhs}$)!**

---

## 4.2. Thuật toán Rừng ngẫu nhiên (Random Forest Regressor - Kỹ thuật Bagging)

### 4.2.1. Nguyên lý Ensemble Bagging và Cơ chế Giảm phương sai (Variance Reduction)
Mặc dù việc cắt tỉa sớm giúp Decision Tree giảm mạnh quá khớp, một cây đơn lẻ vẫn đối mặt với **đánh đổi Chệch – Phương sai (Bias-Variance Tradeoff)** cố hữu: giới hạn độ sâu quá chặt sẽ làm tăng độ chệch (bỏ lỡ các mẫu tinh vi ở địa phương), trong khi nới lỏng độ sâu lại làm phương sai bùng nổ.

**Random Forest** (Breiman, 2001) giải quyết triệt để vấn đề này bằng kỹ thuật học tổ hợp **Bagging (Bootstrap Aggregating)** kết hợp **chọn ngẫu nhiên tập con đặc trưng (Random Feature Subspace)**:

```mermaid
graph LR
    A["Tập Train gốc (N mẫu, p đặc trưng)"] --> B1["Mẫu Bootstrap 1 (có hoàn lại)"]
    A --> B2["Mẫu Bootstrap 2 (có hoàn lại)"]
    A --> BK["Mẫu Bootstrap B (có hoàn lại)"]
    B1 -->|Chọn ngẫu nhiên m = max_features tại mỗi nút| T1["Cây CART T_1(x)"]
    B2 -->|Chọn ngẫu nhiên m = max_features tại mỗi nút| T2["Cây CART T_2(x)"]
    BK -->|Chọn ngẫu nhiên m = max_features tại mỗi nút| TK["Cây CART T_B(x)"]
    T1 --> AGG["Trung bình cộng dự đoán (Log-scale)\nz_hat = (1/B) * Sum T_b(x)"]
    T2 --> AGG
    TK --> AGG
    AGG --> OUT["Giải logarit: y_hat = exp(z_hat) - 1"]
```

**Cơ sở toán học của cơ chế Giảm phương sai:**  
Giả sử mỗi cây thành phần $T_b(x)$ có cùng phương sai $\sigma^2$ và hệ số tương quan cặp trung bình giữa hai cây bất kỳ là $\rho \in [0, 1]$. Phương sai của dự đoán trung bình trên $B$ cây được chứng minh bằng:
$$\text{Var}\left(\frac{1}{B}\sum_{b=1}^{B} T_b(x)\right) = \rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2$$

Từ phương trình trên rút ra hai cơ chế cốt lõi của Random Forest:
1. **Vai trò của `n_estimators` ($B$):** Khi tăng số lượng cây $B$, số hạng thứ hai $\frac{1-\rho}{B}\sigma^2 \rightarrow 0$, triệt tiêu sai số ngẫu nhiên do lấy mẫu của từng cây đơn lẻ mà **không làm tăng độ chệch (Bias)** và không gây quá khớp khi tăng $B$.
2. **Vai trò của `max_features` ($m < p$):** Nếu mọi cây đều được xét toàn bộ $p$ biến tại mọi nút, các biến mạnh áp đảo (như `grade`, `sqft_living` hay `Super_Area_SqFt`) sẽ luôn được chọn làm gốc, khiến các cây rất giống nhau ($\rho \rightarrow 1$) và giới hạn khả năng giảm phương sai. Việc chỉ xét một tập con ngẫu nhiên $m < p$ đặc trưng tại mỗi phép tách giúp **phá vỡ sự tương quan giữa các cây (decorrelate trees)**, kéo $\rho$ xuống thấp để giảm phương sai tổng thể sâu hơn nữa.

### 4.2.2. Tinh chỉnh siêu tham số Random Forest bằng 5-Fold `RandomizedSearchCV`
Nhóm tối ưu đồng thời 4 siêu tham số cốt lõi (`n_estimators` $\in \{120, 200, 300\}$, `max_depth` $\in \{15, 20, 25, \text{None}\}$, `max_features` $\in \{0.5, 0.7, \text{"sqrt"}, 1.0\}$, `min_samples_leaf` $\in \{1, 2, 4, 8\}$) qua 5-Fold `RandomizedSearchCV` (mục tiêu cực tiểu hóa log-RMSE / RMSLE):

* **Bộ 1 (King County):** Bộ tham số tối ưu tìm được gồm `n_estimators=300`, `max_depth=20`, `max_features=0.7`, `min_samples_leaf=2` (độ sâu trung bình $20.0$, trung bình $4,308.9$ lá/cây; thời gian huấn luyện trên toàn tập Train chỉ **$3.62\text{ giây}$**).
  * *Nhận xét:* Dữ liệu King County có tín hiệu vị trí GPS (`lat`, `long`) rất sắc nét và ít nhiễu nên mô hình hưởng lợi từ cây sâu hơn (`max_depth=20`, `min_samples_leaf=2`) kết hợp `300` cây và `max_features=0.7` để giảm phương sai.
* **Bộ 2 (Indian Urban):** Bộ tham số tối ưu gồm `n_estimators=120`, `max_depth=15`, `max_features=0.5`, `min_samples_leaf=8` (độ sâu trung bình $15.0$, trung bình $2,427.7$ lá/cây; thời gian huấn luyện **$2.83\text{ giây}$**).
  * *Nhận xét:* Thị trường Ấn Độ có phương sai nhiễu nội tại cao hơn và tồn tại cặp biến đa cộng tuyến rất mạnh (`Super_Area_SqFt` vs `Carpet_Area_SqFt`), do đó mô hình tối ưu tự động chọn **điều quy mạnh hơn** (`min_samples_leaf=8`, `max_depth=15`) và cắt giảm tập đặc trưng ứng viên xuống **`max_features=0.5`** để tăng tính đa dạng giữa các cây.

### 4.2.3. Kiểm chứng thực nghiệm Giảm phương sai trên 5-Fold Cross-Validation
Để chứng minh định lượng cơ chế giảm phương sai của Random Forest so với Decision Tree đơn lẻ, nhóm ghi nhận chỉ số $R^2$ trên từng fold riêng biệt trong 5-Fold CV:

**Bảng 4.2: Đối chiếu độ ổn định 5-Fold CV $R^2$ giữa Decision Tree và Random Forest**

| Bộ dữ liệu | Mô hình | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Trung bình (Mean) | Độ lệch chuẩn (Std) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **King County** | Decision Tree (Unconstrained) | $0.6998$ | $0.7596$ | $0.7525$ | $0.7528$ | $0.7590$ | $0.7447$ | $0.0227$ |
| | Decision Tree (Tuned) | $0.7483$ | $0.8287$ | $0.7902$ | $0.7697$ | $0.7976$ | $0.7869$ | $0.0270$ |
| | **Random Forest (Tuned)** | **$0.8407$** | **$0.8706$** | **$0.8594$** | **$0.8511$** | **$0.8864$** | **$0.8616$** | **$0.0158$** |
| **Indian Urban** | Decision Tree (Unconstrained) | $0.5416$ | $0.5281$ | $0.5850$ | $0.4846$ | $0.5224$ | $0.5323$ | $0.0324$ |
| | Decision Tree (Tuned) | $0.7654$ | $0.7720$ | $0.7852$ | $0.7465$ | $0.7740$ | $0.7686$ | $0.0128$ |
| | **Random Forest (Tuned)** | **$0.7822$** | **$0.7862$** | **$0.8047$** | **$0.7650$** | **$0.7954$** | **$0.7867$** | **$0.0133$** |

* Trên **King County**, Random Forest không chỉ nâng điểm trung bình 5-Fold CV $R^2$ thêm **$+0.0747$** so với Decision Tree Tuned ($0.7869 \rightarrow 0.8616$), mà còn cắt giảm độ lệch chuẩn giữa các fold đi **$41.5\%$** (từ $0.0270$ xuống $0.0158$). Trên mọi fold đơn lẻ, Random Forest đều thắng tuyệt đối Decision Tree từ $4.2\%$ đến $9.2\%$ điểm $R^2$.
* Trên **Indian Urban**, độ lệch chuẩn giữa các fold của Random Forest ($0.0133$) giảm **$59.0\%$** so với cây tự do ($0.0324$), đồng thời nâng CV $R^2$ trung bình lên **$0.7867$** và giảm CV RMSLE xuống **$0.2974 \pm 0.0037$**.

![Phân tích Giảm phương sai King County](../../results/figures/d1_dt_vs_rf_variance.png)

![Phân tích Giảm phương sai Indian Urban](../../results/figures/d2_dt_vs_rf_variance.png)

---

## 4.3. Phân tích Mức độ Quan trọng Đặc trưng (Feature Importance)

Random Forest định lượng mức độ quan trọng của từng đặc trưng theo cơ chế **Mean Decrease in Impurity (MDI)** — tức tổng mức giảm phương sai (MSE trên $\ln(1+y)$) chuẩn hóa mà đặc trưng đó đóng góp trên toàn bộ các nút phân nhánh của tất cả các cây trong rừng. Nhằm đánh giá chính xác vai trò của các biến danh mục đã được One-Hot Encoding (như $70$ cột `zipcode_*` hay $10$ cột `City_*`), hàm `aggregate_feature_importances()` trong `common/plots.py` cộng gộp tổng tỷ trọng đóng góp về từng đặc trưng gốc.

**Bảng 4.3: Xếp hạng Top 10 Đặc trưng quan trọng nhất từ Random Forest (đã gộp biến danh mục)**

| Hạng | King County (Hoa Kỳ) | Tỷ trọng (%) | Indian Urban (Ấn Độ) | Tỷ trọng (%) |
| :---: | :--- | :---: | :--- | :---: |
| **1** | `lat` *(Vĩ độ GPS)* | **$30.05\%$** | `Super_Area_SqFt` *(Diện tích xây dựng)* | **$34.61\%$** |
| **2** | `grade` *(Chất lượng thiết kế/thi công)* | **$27.54\%$** | `City` *(10 Thành phố gộp)* | **$29.91\%$** |
| **3** | `sqft_living` *(Diện tích sinh hoạt)* | **$21.96\%$** | `Carpet_Area_SqFt` *(Diện tích lọt lòng)* | **$15.61\%$** |
| **4** | `long` *(Kinh độ GPS)* | $4.02\%$ | `Locality_Type` *(Phân khúc khu vực)* | **$14.70\%$** |
| **5** | `sqft_living15` *(Diện tích 15 nhà lân cận)* | $3.55\%$ | `Age_of_Property` *(Tuổi thọ công trình)* | $1.99\%$ |
| **6** | `sqft_above` *(Diện tích phần nổi)* | $1.92\%$ | `Distance_to_City_Center_km` | $1.81\%$ |
| **7** | `house_age` *(Tuổi nhà)* | $1.48\%$ | `Distance_to_Metro_km` | $0.35\%$ |
| **8** | `sqft_lot15` *(Diện tích đất 15 nhà lân cận)* | $1.44\%$ | `Total_Floors` *(Tổng số tầng)* | $0.27\%$ |
| **9** | `sqft_lot` *(Diện tích khuôn viên đất)* | $1.44\%$ | `Floor_Number` *(Vị trí tầng)* | $0.24\%$ |
| **10** | `yr_built` *(Năm xây dựng)* | $1.39\%$ | `Property_Type` *(Loại hình BĐS)* | $0.12\%$ |

**Những phát hiện kinh tế – dữ liệu nổi bật từ Feature Importance:**
1. **Sức mạnh nắm bắt vị trí phi tuyến tại King County (`lat` chiếm $30.05\%$):**
   * Ở Chương 1, phân tích tương quan tuyến tính Pearson chỉ ghi nhận `lat` đạt $r = 0.31$ (thấp hơn rất nhiều so với `sqft_living` $r = 0.70$ và `grade` $r = 0.67$). Tuy nhiên, trong Random Forest, **`lat` vươn lên vị trí số 1 ($30.05\%$)**, kết hợp với `long` ($4.02\%$) và `zipcode` ($1.32\%$) tạo thành nhóm vị trí địa lý chiếm tới **$35.39\%$** sức mạnh dự báo.
   * **Lý giải:** Giá nhà tại King County không tăng đều đơn điệu từ Nam lên Bắc mà tạo thành các **cụm địa lý phi tuyến sắc nét** quanh trung tâm Seattle, bán đảo Mercer Island và bờ hồ Washington (vùng vĩ độ $47.55^\circ - 47.70^\circ$). Mô hình cây chia lưới tọa độ GPS $(lat, long)$ cực kỳ linh hoạt — đây chính là nguyên nhân cốt lõi giúp Random Forest vượt qua hồi quy tuyến tính trên King County.
   * Ba đặc trưng hàng đầu (`lat`, `grade`, `sqft_living`) giải thích tới **$79.55\%$** tổng độ biến thiên giá nhà.
2. **Cấu trúc tập trung cực độ tại Indian Urban (Top 4 chiếm $94.83\%$):**
   * Bốn yếu tố nền tảng gồm `Super_Area_SqFt` ($34.61\%$), `City` ($29.91\%$), `Carpet_Area_SqFt` ($15.61\%$) và `Locality_Type` ($14.70\%$) chi phối tới **$94.83\%$** quyết định định giá của mô hình.
   * Hai biến diện tích đa cộng tuyến (`Super_Area_SqFt` và `Carpet_Area_SqFt`) cùng chia sẻ tổng cộng **$50.22\%$** tỷ trọng nhờ tham số `max_features=0.5` giúp cả hai luân phiên được chọn ở các cây khác nhau thay vì bị triệt tiêu như Lasso.
   * Các biến tiện ích nhị phân (`Gated_Community`: $0.06\%$, `Parking`: $0.05\%$, `Lift_Available`: $< 0.01\%$) và số phòng (`BHK`: $0.09\%$, `Bathrooms`: $0.10\%$) có mức đóng góp rất nhỏ vì thông tin về quy mô và đẳng cấp căn hộ đã được phản ánh trực tiếp trong diện tích sàn và phân khúc `Locality_Type`.

![Feature Importance King County](../../results/figures/d1_rf_feature_importance.png)

![Feature Importance Indian Urban](../../results/figures/d2_rf_feature_importance.png)

---

## 4.4. Kết quả Thực nghiệm Tổng hợp, Chẩn đoán Phần dư và Đối sánh với Baseline

Toàn bộ thí nghiệm được triển khai và ghi nhận tự động qua `common/models/trees.py` (kết quả lưu tại `results/tree_models_results.csv`), đánh giá thống nhất trên thang đo giá trị gốc (USD và Lakhs INR) bằng `common/metrics.py` để so sánh trực tiếp với nhóm Baseline của Chương 3 (`results/baseline_linear_results.csv`):

**Bảng 4.4: Đối sánh hiệu năng giữa Nhóm Baseline (Chương 3) và Nhóm Cây quyết định (Chương 4)**

| Bộ dữ liệu | Mô hình triển khai | Train $R^2$ | 5-Fold CV $R^2$ | Test $R^2$ | Test RMSE | Test RMSLE | Test MAE | Test MAPE (%) | Thời gian train |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **King County** | Linear Regression (OLS) *(Ch.3)* | — | $0.7828$ | $0.8717$ | $133,412.02$ | $0.1855$ | $\$74,431.08$ | $13.84\%$ | — |
| *(Mỹ - USD)* | Ridge Regression (L2) *(Ch.3)* | — | $0.7828$ | $0.8717$ | $133,409.32$ | $0.1855$ | $\$74,431.32$ | $13.84\%$ | — |
| | Lasso Regression (L1) *(Ch.3)* | — | $0.7853$ | $0.8716$ | $133,478.56$ | $0.1862$ | $\$74,716.70$ | $13.92\%$ | — |
| | Decision Tree (Unconstrained) | $1.0000$ | $0.7447$ | $0.7745$ | $176,888.23$ | $0.2497$ | $\$99,620.94$ | $18.21\%$ | $0.26\text{s}$ |
| | Decision Tree (Tuned) | $0.8443$ | $0.7869$ | $0.7871$ | $171,865.86$ | $0.2206$ | $\$91,987.50$ | $16.27\%$ | $0.17\text{s}$ |
| | **Random Forest (Tuned)** | **$0.9673$** | **$0.8616$** | **$0.8765$** | **$130,900.70$** | **$0.1778$** | **$\$69,924.12$** | **$12.61\%$** | **$3.62\text{s}$** |
| **Indian Urban** | Linear Regression (OLS) *(Ch.3)* | — | $0.7551$ | $0.7261$ | $78.65$ | $0.3154$ | $35.54\text{ L}$ | $25.97\%$ | — |
| *(Ấn Độ - Lakhs)*| Ridge Regression (L2) *(Ch.3)* | — | $0.7551$ | $0.7261$ | $78.65$ | $0.3154$ | $35.54\text{ L}$ | $25.97\%$ | — |
| | Lasso Regression (L1) *(Ch.3)* | — | $0.7553$ | $0.7263$ | $78.62$ | $0.3154$ | $35.54\text{ L}$ | $25.97\%$ | — |
| | Decision Tree (Unconstrained) | $1.0000$ | $0.5323$ | $0.5532$ | $100.45$ | $0.4302$ | $48.00\text{ L}$ | $36.44\%$ | $0.84\text{s}$ |
| | Decision Tree (Tuned) | $0.8049$ | $0.7686$ | $0.7386$ | $76.83$ | $0.3188$ | $35.33\text{ L}$ | $26.02\%$ | $0.46\text{s}$ |
| | **Random Forest (Tuned)** | **$0.8349$** | **$0.7867$** | **$0.7563$** | **$74.18$** | **$0.2984$** | **$33.17\text{ L}$** | **$24.29\%$** | **$2.83\text{s}$** |

### Nhận xét và Chẩn đoán Sai số (Predicted vs Actual & Residual Plots)
1. **Bước nhảy vọt toàn diện của Random Forest so với Baseline (Chương 3):**
   * **Trên King County:** Random Forest vượt qua toàn bộ 3 mô hình Baseline trên **mọi chỉ số**: 5-Fold CV $R^2$ nhảy vọt **$+0.0763$** ($0.7853 \rightarrow 0.8616$), Test $R^2$ đạt **$0.8765$**, Test RMSLE giảm từ $0.1855 \rightarrow \mathbf{0.1778}$, Test MAE giảm hơn **$\$4,507$** (từ $\$74,431 \rightarrow \mathbf{\$69,924}$), và Test MAPE giảm $1.23$ điểm phần trăm xuống còn **$12.61\%$**.
   * **Trên Indian Urban:** Sự cải thiện còn rõ nét hơn nhờ khả năng nắm bắt tương tác phi tuyến giữa `City`, `Locality_Type` và diện tích: Test $R^2$ tăng **$+0.0300$** ($0.7263 \rightarrow \mathbf{0.7563}$), Test RMSLE giảm từ $0.3154 \rightarrow \mathbf{0.2984}$, Test MAE giảm từ $35.54 \rightarrow \mathbf{33.17\text{ Lakhs}}$ và Test MAPE giảm từ $25.97\% \rightarrow \mathbf{24.29\%}$.

![So sánh R2 Baseline vs Tree-based](../../results/figures/comparison_baseline_vs_trees_r2.png)

![So sánh RMSLE Baseline vs Tree-based](../../results/figures/comparison_baseline_vs_trees_rmsle.png)

2. **Chẩn đoán Biểu đồ Predicted vs Actual & Phần dư (Residual Diagnostics):**
   * **King County (RF):** Các điểm dự đoán bám sát đường lý tưởng $y = \hat{y}$ xuyên suốt từ phân khúc phổ thông đến trên $\$2\text{ triệu}$. Trên không gian logarit, phần dư phân bố cân đối quanh $0$ với **$\text{Mean} = 0.006$, $\text{Std} = 0.178$, $\text{Skewness} = -0.21$**, đỉnh nhọn tập trung sát trục $0$, thỏa mãn tốt giả định sai số không chệch và phương sai ổn định.
   * **Indian Urban (RF):** Phần dư logarit có **$\text{Mean} = -0.003$, $\text{Std} = 0.298$, $\text{Skewness} = 0.51$**, dải sai số tương đối đồng đều theo giá dự đoán. Tuy nhiên, ở phần đuôi phải ($\text{residual} > 0.75$) xuất hiện một cụm nhỏ các căn hộ bị dự đoán thấp hơn thực tế (under-prediction) — đây là đặc thù của thuật toán cây khi không thể ngoại suy vượt quá giá trị trung bình lá lớn nhất ở phân khúc biệt thự siêu sang, đồng thời là dữ liệu quan trọng phục vụ bước Phân tích sai số chuyên sâu (Error Analysis) ở Chương 6.

![Predicted vs Actual King County RF](../../results/figures/d1_rf_predicted_vs_actual.png)

![Residuals King County RF](../../results/figures/d1_rf_residuals.png)

![Predicted vs Actual Indian Urban RF](../../results/figures/d2_rf_predicted_vs_actual.png)

![Residuals Indian Urban RF](../../results/figures/d2_rf_residuals.png)

---

## 4.5. Xây dựng Thư viện Trực quan hóa dùng chung (`common/plots.py`) và Kết luận Chương 4

### 4.5.1. Kiến trúc thư viện đồ thị dùng chung `common/plots.py`
Nhằm thống nhất thẩm mỹ học thuật, hỗ trợ hiển thị tiếng Việt Unicode sắc nét (`DejaVu Sans`, độ phân giải `200 DPI`) và tái sử dụng cho toàn bộ các chương tiếp theo (Chương 5 của Tùng và Chương 6 của Hùng), mô-đun `common/plots.py` được thiết kế với 7 hàm chuyên biệt:
1. `plot_predicted_vs_actual(...)`: Biểu đồ phân tán Giá thực tế vs Dự đoán kèm đường $y = \hat{y}$ và hộp tóm tắt $R^2$, RMSLE, MAE.
2. `plot_residuals(...)`: Biểu đồ kép (Residuals vs Predicted + Histogram/KDE đối chiếu đường chuẩn Gaussian lý thuyết kèm Mean, Std, Skew).
3. `plot_overfitting_curve(...)`: Biểu đồ phân tích khoảng cách quá khớp Train vs 5-Fold CV vs Test theo `max_depth`.
4. `plot_shallow_tree(...)`: Trực quan hóa cấu trúc cây quyết định nông (`max_depth = 3`).
5. `plot_feature_importance(...)` & `aggregate_feature_importances(...)`: Xếp hạng Top-N đặc trưng quan trọng nhất kèm tính năng gộp nhóm biến One-Hot về đặc trưng gốc.
6. `plot_cv_variance_comparison(...)`: Trực quan hóa hộp phân tán (Boxplot + Fold curve) kiểm chứng cơ chế giảm phương sai qua 5-Fold CV.
7. `plot_model_comparison(...)`: Biểu đồ cột nhóm đối sánh đồng thời nhiều mô hình trên 2 thị trường theo bất kỳ chỉ số nào ($R^2$, RMSLE, MAE, MAPE, Training Time) phục vụ bảng tổng kết Chương 6.

### 4.5.2. Kết luận Chương 4 và Định hướng sang Chương 5
* **Decision Tree** mang lại khả năng diễn giải trực quan cao thông qua các luật phân nhánh rẽ nhánh rõ ràng, nhưng cực kỳ dễ quá khớp khi không giới hạn độ sâu ($R^2_{\text{Train}} = 1.0000$ trong khi $R^2_{\text{Test}}$ rơi xuống $0.5532$ trên Indian Urban). Việc cắt tỉa sớm (`min_samples_leaf=20`, `max_depth` tối ưu) đã khắc phục mạnh hiện tượng này.
* **Random Forest** chứng minh xuất sắc sức mạnh của **Ensemble Bagging & Random Feature Subspace**, giảm mạnh phương sai giữa các fold và **thiết lập kỷ lục hiệu năng mới vượt qua toàn bộ nhóm Baseline Chương 3 trên cả 2 thị trường** ($R^2 = 0.8765$, $\text{RMSLE} = 0.1778$ ở King County; $R^2 = 0.7563$, $\text{RMSLE} = 0.2984$ ở Indian Urban).
* **Hạn chế gợi mở Chương 5:** Vì Random Forest xây dựng các cây **độc lập song song** để giảm phương sai (Variance) chứ không học sửa lỗi tuần tự để giảm độ chệch (Bias), mô hình vẫn còn dư địa cải thiện ở các sai số có cấu trúc và phân khúc giá cao. Điều này tạo tiền đề trực tiếp để ở **Chương 5**, nhóm triển khai các thuật toán học nâng cao gồm **Mạng nơ-ron đa tầng (MLPRegressor)** và **Gradient Boosting (XGBoost/LightGBM)** — nơi các cây được huấn luyện tuần tự để hiệu chỉnh trực tiếp phần dư của bước trước.
