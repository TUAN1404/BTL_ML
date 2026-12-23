# NỘI DUNG BÁO CÁO BÀI TẬP LỚN: CHƯƠNG 1, CHƯƠNG 2 & CHƯƠNG 3
**Đề tài:** Dự đoán giá bất động sản (House Price Prediction)  
**Môn học:** Học máy (Machine Learning) - Học viện Công nghệ Bưu chính Viễn thông (PTIT)  
**Thành viên phụ trách:** Tuấn (Data & Baseline Lead)  

---

# CHƯƠNG 1: GIỚI THIỆU ĐỀ TÀI VÀ PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA)

## 1.1. Đặt vấn đề và Mục tiêu nghiên cứu

### 1.1.1. Thực tiễn bài toán định giá bất động sản tự động (AVM)
Thị trường bất động sản đóng vai trò là một trong những trụ cột quan trọng nhất của nền kinh tế toàn cầu. Tuy nhiên, việc định giá một căn nhà theo phương pháp truyền thống thường phụ thuộc nặng nề vào đánh giá chủ quan của thẩm định viên, tiêu tốn nhiều thời gian và dễ phát sinh sai số do thiên kiến cá nhân. Sự bùng nổ của dữ liệu lớn (Big Data) cùng các kỹ thuật Học máy (Machine Learning) hiện đại đã mở ra giải pháp xây dựng các Hệ thống Định giá Bất động sản Tự động (Automated Valuation Models - AVM). Hệ thống này cho phép suy luận giá trị thị trường của bất động sản một cách khách quan, chính xác và tức thì dựa trên các đặc trưng cấu trúc vật lý, vị trí địa lý và các tiện ích đi kèm.

### 1.1.2. Mục tiêu nghiên cứu và Phạm vi bài toán
Đề tài tập trung nghiên cứu bài toán **Học máy có giám sát (Supervised Learning)** dưới dạng bài toán **Hồi quy (Regression)**. Mục tiêu trọng tâm bao gồm:
1. Khám phá và xử lý triệt để các khiếm khuyết trong dữ liệu giao dịch nhà ở thực tế.
2. Xây dựng quy trình tiền xử lý dữ liệu chuẩn mực, triệt tiêu 100% rủi ro rò rỉ dữ liệu (Data Leakage).
3. Triển khai, đối sánh và tinh chỉnh 6 thuật toán hồi quy kinh điển: Hồi quy tuyến tính (OLS), Ridge Regression, Lasso Regression, Decision Tree, Random Forest, Multi-Layer Perceptron (MLP) và Gradient Boosting (XGBoost/LightGBM).
4. Phân tích nguyên nhân sai số mô hình (Error Analysis) và đóng gói mô hình tốt nhất thành ứng dụng Web tương tác phục vụ người dùng cuối.

---

## 1.2. Tổng quan về hai bộ dữ liệu thực nghiệm

Nhóm tiến hành thực nghiệm song song trên hai thị trường bất động sản đại diện cho hai bối cảnh kinh tế - xã hội hoàn toàn khác biệt:

### 1.2.1. Bộ dữ liệu 1: King County House Sales (Washington, Hoa Kỳ)
* **Nguồn dữ liệu:** Dữ liệu giao dịch nhà ở thực tế tại hạt King County, bang Washington (khu vực bao gồm thành phố Seattle, trụ sở của Microsoft, Amazon và Boeing) từ tháng 5/2014 đến tháng 5/2015.
* **Quy mô:** $21,613$ dòng dữ liệu gốc với $21$ cột thuộc tính.
* **Biến mục tiêu ($y$):** `price` - Giá bán thực tế của bất động sản (đơn vị: Đô la Mỹ - USD, $).
* **Các đặc trưng chính:** Diện tích sàn sinh hoạt (`sqft_living`), diện tích đất (`sqft_lot`), số phòng ngủ (`bedrooms`), số phòng tắm (`bathrooms`), số tầng (`floors`), tầm nhìn (`view`), view hồ/biển (`waterfront`), năm xây dựng (`yr_built`), năm cải tạo (`yr_renovated`), mã bưu chính (`zipcode`), tọa độ vĩ độ (`lat`) và kinh độ (`long`).

### 1.2.2. Bộ dữ liệu 2: Indian Urban Housing (Thị trường Đô thị Ấn Độ)
* **Nguồn dữ liệu:** Dữ liệu bất động sản tại 10 đại đô thị phát triển bậc nhất Ấn Độ (Mumbai, Delhi, Bangalore, Hyderabad, Chennai, Kolkata, Pune, Ahmedabad, Chandigarh, Jaipur).
* **Quy mô:** $80,000$ dòng dữ liệu gốc với $18$ cột thuộc tính.
* **Biến mục tiêu ($y$):** `Price_INR_Lakhs` - Giá bất động sản (đơn vị: Lakhs INR; $1\text{ Lakh} = 100,000\text{ Rupee} \approx 30,000,000\text{ VNĐ}$).
* **Các đặc trưng chính:** Thành phố (`City`), loại hình bất động sản (`Property_Type`), số phòng ngủ-khách-bếp (`BHK`), số phòng tắm (`Bathrooms`), diện tích xây dựng (`Super_Area_SqFt`), diện tích sử dụng lọt lòng (`Carpet_Area_SqFt`), tầng số (`Floor_Number`), tổng số tầng tòa nhà (`Total_Floors`), tuổi thọ công trình (`Age_of_Property`), các tiện ích an ninh (`Parking`, `Lift_Available`, `Gated_Community`), và phân khúc vị trí (`Locality_Type`).

---

## 1.3. Thống kê mô tả và Phân tích phân phối biến mục tiêu

### 1.3.1. Thống kê mô tả các biến định lượng
Bảng thống kê mô tả cho thấy sự phân hóa cực kỳ sâu sắc giữa các phân khúc bất động sản trên cả hai thị trường:

* **Bộ 1 (King County):**
  * Giá bán trung bình: $\$540,088$ (độ lệch chuẩn: $\$367,127$).
  * Giá thấp nhất: $\$75,000$ $\rightarrow$ Giá cao nhất: $\$7,700,000$ (gấp hơn 100 lần).
  * Diện tích sàn `sqft_living` dao động từ $290\text{ sqft}$ đến $13,540\text{ sqft}$.
* **Bộ 2 (Indian Urban - trên tập đã làm sạch `d2_clean.csv`):**
  * Giá bán trung bình: $142.67\text{ Lakhs}$ (độ lệch chuẩn: $147.25\text{ Lakhs}$).
  * Giá thấp nhất: $2.77\text{ Lakhs}$ $\rightarrow$ Giá cao nhất: $3,334.92\text{ Lakhs}$.
  * Diện tích xây dựng `Super_Area_SqFt` dao động từ $100.99\text{ sqft}$ đến $4,502.97\text{ sqft}$ (trung bình $1,410.07\text{ sqft}$).

### 1.3.2. Hiện tượng phân phối lệch phải (Right-Skewed Distribution)
Biểu đồ phân phối tần suất (Histogram & KDE) của biến mục tiêu `price` và `Price_INR_Lakhs` đều thể hiện hiện tượng **lệch phải cực kỳ nghiêm trọng (Right-skewed, hệ số bất đối xứng $\text{Skewness} > 3.5$)**:
* Đại đa số các căn nhà tập trung ở phân khúc bình dân và trung cấp (vùng mật độ cao dưới $\$600,000$ hoặc dưới $150\text{ Lakhs}$).
* Phần đuôi bên phải kéo dài với số lượng nhỏ các căn biệt thự triệu đô / căn hộ hạng sang có giá trị đột biến.

### 1.3.3. Cơ sở toán học của phép biến đổi Logarit tự nhiên $\ln(1+y)$
Nếu áp dụng trực tiếp hàm mất mát sai số bình phương trung bình ($MSE = \frac{1}{N}\sum(y_i - \hat{y}_i)^2$) trên thang đo gốc, các thuật toán tối ưu hóa (như Gradient Descent) sẽ bị chi phối gần như hoàn toàn bởi một số ít căn nhà siêu sang (do sai số bình phương của các căn triệu đô lên tới hàng nghìn tỷ). Điều này khiến mô hình hy sinh độ chính xác trên $95\%$ các căn nhà tầm trung để cố gắng khớp các căn nhà cá biệt.

Để khắc phục, nhóm áp dụng phép biến đổi logarit:
$$z = \ln(1 + y) \iff y = \exp(z) - 1$$
* **Tác dụng:**
  1. Nén khoảng cách của các giá trị ngoại lai cực lớn, đưa phân phối biến mục tiêu về dạng chuẩn (Gaussian-like).
  2. Ổn định phương sai sai số (Homoscedasticity), thỏa mãn giả định cốt lõi của lý thuyết hồi quy OLS.
  3. Đảm bảo giá trị suy luận sau khi giải logarit ($\exp(\hat{z}) - 1$) luôn dương ($\ge 0$), triệt tiêu hoàn toàn rủi ro dự đoán ra giá nhà âm.

---

## 1.4. Phân tích tương quan đặc trưng (Correlation Analysis)

Ma trận tương quan Pearson ($r$) cho thấy các quy luật định giá bất động sản nổi bật:
1. **Yếu tố diện tích sàn sinh hoạt là động lực chính:** 
   * Ở King County, `sqft_living` có hệ số tương quan với giá cao nhất ($r = 0.70$). Tiếp theo là cấp bậc chất lượng thiết kế/vật liệu `grade` ($r = 0.67$), diện tích phần nổi `sqft_above` ($r = 0.61$) và số phòng tắm `bathrooms` ($r = 0.53$).
   * Ở Indian Urban (`d2_clean.csv`), diện tích xây dựng `Super_Area_SqFt` ($r = 0.63$) và diện tích lọt lòng `Carpet_Area_SqFt` ($r = 0.62$) là hai biến định lượng tương quan mạnh nhất với giá căn hộ; đồng thời hai biến diện tích này tương quan gần như tuyệt đối với nhau ($r = 0.98$).
2. **Yếu tố vị trí địa lý:**
   * Tọa độ vĩ độ (`lat`) ở King County tương quan thuận rõ rệt ($r = 0.31$), phản ánh xu hướng giá nhà tăng mạnh khi tiến về phía Bắc (khu vực trung tâm kinh tế Seattle và vùng lân cận hồ Washington).
   * Tại Ấn Độ, giá nhà phân hóa mạnh theo thành phố (`City`), các siêu đô thị như Mumbai và Delhi có mức giá trên mỗi mét vuông cao hơn gấp 3-4 lần so với các thành phố như Jaipur hay Kolkata.

---

# CHƯƠNG 2: ĐÁNH GIÁ CHẤT LƯỢNG DỮ LIỆU VÀ QUY TRÌNH TIỀN XỬ LÝ

## 2.1. Đánh giá chất lượng dữ liệu ban đầu

Trước khi tiến hành huấn luyện, một cuộc kiểm định toàn diện chất lượng dữ liệu được thực thi:
1. **Giá trị khuyết thiếu (Missing Values):** Cả hai tập dữ liệu gốc đều có tỷ lệ khuyết thiếu bằng $0.00\%$ trên mọi cột. Điều này loại trừ nhu cầu phải điền khuyết thiếu bằng các phương pháp nội suy phức tạp ở tầng dữ liệu thô.
2. **Tính trùng lặp bản ghi (Duplicate Records):** Không có bản ghi nào bị lặp lại toàn bộ các thuộc tính.

---

## 2.2. Xử lý ngoại lai bất thường và Lỗi nhập liệu thực tế

Nhóm kiên định nguyên tắc: **Chỉ loại bỏ các điểm dữ liệu vi phạm tính hợp lý logic hoặc lỗi nhập liệu hiển nhiên (Data Entry Typos); tuyệt đối không xóa các căn nhà giá cao thuộc phân khúc hạng sang thực tế.**

### 2.2.1. Bộ 1: Loại bỏ lỗi gõ phím căn nhà 33 phòng ngủ
* **Phát hiện:** Bản ghi có mã `id = 15870` ghi nhận căn nhà có tới $33$ phòng ngủ (`bedrooms = 33`), $1.75$ phòng tắm, nhưng diện tích sinh hoạt chỉ vỏn vẹn $1,620\text{ sqft}$ và giá bán $\$640,000$.
* **Đánh giá bản chất:** Một căn nhà $1,620\text{ sqft}$ ($\approx 150\text{ m}^2$) không thể chứa 33 phòng ngủ kèm 1.75 phòng tắm. Đây là lỗi gõ phím hiển nhiên của nhân viên nhập liệu (gõ lặp số 3 thành 33 thay vì 3 phòng ngủ).
* **Xử lý:** Loại bỏ chính xác bản ghi này ($1$ dòng), giảm kích thước Bộ 1 từ $21,613$ xuống $21,612$ dòng.

### 2.2.2. Bộ 2: Xử lý 33 căn hộ có diện tích cực nhỏ phi thực tế
* **Phát hiện:** Quét dữ liệu ghi nhận $33$ căn hộ có diện tích xây dựng `Super_Area_SqFt < 100` (nhiều căn chỉ ghi $5, 10, 15\text{ sqft}$, nhỏ nhất là $16\text{ sqft} \approx 1.5\text{ m}^2$).
* **Đánh giá bản chất:** Trong quy chuẩn quy hoạch nhà ở đô thị tại Ấn Độ, không tồn tại căn hộ độc lập nào có diện tích dưới $100\text{ sqft}$ ($< 9.3\text{ m}^2$). Đây là các trường hợp nhập sai đơn vị đo lường (nhập theo mét vuông thay vì feet vuông) hoặc gõ thiếu số 0.
* **Xử lý:** Loại bỏ $33$ bản ghi này ($0.04\%$ dữ liệu), đưa kích thước Bộ 2 từ $80,000$ về $79,967$ dòng hợp lệ.
* **Xác thực logic tầng và diện tích:** Kiểm tra điều kiện `Floor_Number <= Total_Floors` và `Carpet_Area_SqFt <= Super_Area_SqFt` xác nhận đạt $100\%$ tính hợp lệ.

---

## 2.3. Kỹ thuật trích xuất đặc trưng mới (Feature Engineering)

Nhóm tiến hành trích xuất các biến kỹ thuật nội tại theo từng dòng (Row-wise operation) để hỗ trợ mô hình tuyến tính:
1. **Phân rã thời gian:** Phân rã chuỗi thời gian `date` (định dạng `%Y%m%dT000000`) thành hai biến số: năm giao dịch (`sale_year`) và tháng giao dịch (`sale_month`).
2. **Tuổi của bất động sản (`house_age`):**
   $$\text{house\_age} = \text{sale\_year} - \text{yr\_built}$$
   *Ghi nhận đặc thù miền:* Phát hiện 12 bản ghi có $\text{house\_age} = -1$ (do căn nhà được ký hợp đồng mua bán vào năm 2014 nhưng năm hoàn công xây dựng là 2015 - nhà bán trên giấy / pre-construction). Nhóm giữ nguyên giá trị `-1` trong tập dữ liệu đã chốt (`d1_clean.csv`, `d1_train.csv`, `d1_test.csv`) nhằm bảo toàn tín hiệu giao dịch mua bán trước hoàn công và đảm bảo tính nhất quán tuyệt đối giữa dữ liệu và mã nguồn tiền xử lý.
3. **Cờ cải tạo nhị phân (`renovated`):** Biến `yr_renovated` gốc chứa hơn $95\%$ giá trị $0$ (nhà chưa từng cải tạo). Nhóm chuyển đổi thành biến cờ nhị phân: $\text{renovated} = 1$ nếu $\text{yr\_renovated} > 0$, ngược lại bằng $0$. Cột `yr_renovated` và `date` sau đó được loại bỏ để tránh dư thừa dữ liệu.

---

## 2.4. Chiến lược phân chia dữ liệu và Ngăn chặn rò rỉ dữ liệu (Data Leakage)

Rò rỉ dữ liệu (Data Leakage) là lỗi nghiêm trọng nhất trong các đồ án Học máy. Nhóm đã thiết kế chiến lược phân chia nghiêm ngặt:

```mermaid
graph TD
    A["Dữ liệu gốc King County (21,612 dòng)"] -->|GroupShuffleSplit theo id| B["Train Set: 17,291 dòng (80%)"]
    A -->|0% ID trùng lặp| C["Test Set: 4,321 dòng (20%)"]
    B -->|Loại bỏ cột id| D["d1_train.csv (22 cột)"]
    C -->|Loại bỏ cột id| E["d1_test.csv (22 cột)"]
```

### 2.4.1. Bộ 1: Kỹ thuật GroupShuffleSplit theo nhóm định danh `id`
* **Vấn đề rò rỉ tiềm ẩn:** Trong dữ liệu King County, có nhiều bất động sản được bán lặp lại từ 2 đến 3 lần trong khoảng 2014-2015 (cùng một mã `id` xuất hiện ở nhiều dòng). Nếu chia ngẫu nhiên thông thường (`train_test_split`), căn nhà A bán lần 1 rơi vào Train, nhưng bán lần 2 lại rơi vào Test. Mô hình sẽ "học vẹt" giá của căn A ở Train để dự đoán Test, dẫn đến điểm $R^2$ ảo rất cao nhưng vô dụng trong thực tế.
* **Giải pháp:** Sử dụng `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` với `groups = df['id']`. Toàn bộ lịch sử bán của bất kỳ căn nhà nào đều chỉ được nằm trọn vẹn ở tập Train HOẶC tập Test.
* **Kết quả:** Giao giữa tập ID của Train và Test: $\text{ID}_{\text{Train}} \cap \text{ID}_{\text{Test}} = \emptyset$ (trùng lặp $0\%$). Sau khi chia xong, cột `id` được loại bỏ hoàn toàn. Tập Train gồm $17,291$ dòng ($80.01\%$), tập Test gồm $4,321$ dòng ($19.99\%$), mỗi file có đúng $22$ cột.

### 2.4.2. Bộ 2: Phân chia ngẫu nhiên 80/20 và Cô lập tập Test kín của Kaggle
* **Vấn đề:** File `data/raw/test.csv` của cuộc thi Kaggle là tập kiểm thử kín (Private Test Set), hoàn toàn không chứa cột nhãn `Price_INR_Lakhs`.
* **Giải pháp:** Nhóm cô lập file `test.csv` này. Toàn bộ tập dữ liệu đã làm sạch $79,967$ dòng được phân chia độc lập bằng `train_test_split(test_size=0.2, random_state=42)`:
  * Tập Train (`d2_train.csv`): $63,973$ dòng ($80.00\%$), $17$ cột.
  * Tập Test (`d2_test.csv`): $15,994$ dòng ($20.00\%$), $17$ cột.
  * Loại bỏ hoàn toàn cột định danh `Property_ID`.

---

## 2.5. Kiểm định độc lập và Nghiệm thu chất lượng dữ liệu

Toàn bộ $4$ file dữ liệu processed (`d1_train`, `d1_test`, `d2_train`, `d2_test`) đã vượt qua hệ thống kiểm thử tự động trong thư mục `tests/` (`pytest`) với tỷ lệ đạt $100\%$:
1. **Tính tái lập tuyệt đối (Reproducibility):** Xóa toàn bộ file và chạy lại quy trình 3 lần độc lập, mã băm SHA-256 của cả 4 file trùng khớp từng bit (ví dụ: `d1_train.csv` luôn đạt SHA-256: `e73642c34d48dcc0ad88eddb58fc4f7357a790cf5bf7f21c1913714b6241b5c8`).
2. **Khớp nối cấu hình (`config_d1.py`, `config_d2.py`):** $100\%$ các cột thuộc 4 nhóm `TARGET`, `NUM`, `CAT`, `ORD` không bị bỏ sót hoặc phân nhóm trùng.
3. **Độ phủ danh mục (Category Coverage):** Biến `zipcode` ở Bộ 1 có đủ $70/70$ mã unique ở cả Train và Test; biến `City` ở Bộ 2 có đủ $10/10$ thành phố; không phát sinh bất kỳ nhãn lạ nào ở tập Test.

---

# CHƯƠNG 3: NHÓM MÔ HÌNH HỒI QUY TUYẾN TÍNH (BASELINE MODELS)

## 3.1. Hồi quy tuyến tính bội cổ điển (OLS) và Phân tích Đa cộng tuyến (VIF)

### 3.1.1. Cơ sở toán học OLS
Mô hình hồi quy tuyến tính bội giả định mối quan hệ giữa biến mục tiêu đã biến đổi logarit $z = \ln(1 + y)$ và vector đặc trưng $X = [x_1, x_2, \dots, x_p]^T$:
$$z = \beta_0 + \sum_{j=1}^p \beta_j x_j + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2)$$
Nghiệm giải tích ước lượng bằng phương pháp Bình phương tối thiểu cổ điển (OLS):
$$\hat{\beta} = (X^T X)^{-1} X^T z$$

### 3.1.2. Hiện tượng Đa cộng tuyến hoàn hảo và Hệ số phóng đại phương sai (VIF)
Hệ số phóng đại phương sai (Variance Inflation Factor - VIF) đo lường mức độ phương sai của ước lượng hệ số hồi quy bị thổi phồng do hiện tượng tương quan giữa các biến giải thích:
$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$
Trong đó $R_j^2$ là hệ số xác định khi hồi quy đặc trưng $x_j$ theo toàn bộ $p-1$ đặc trưng còn lại. Theo quy chuẩn kinh tế lượng, biến có $\text{VIF} > 10$ được xếp vào mức độ đa cộng tuyến nghiêm trọng.

**Bảng kết quả tính toán VIF thực nghiệm trên tập Train:**

| Bộ dữ liệu | Đặc trưng phân tích | Hệ số VIF | Mức độ cảnh báo | Bản chất toán học |
| :--- | :--- | :---: | :---: | :--- |
| **Bộ 1 (King County)** | `sqft_living` | **$\infty$ (inf)** | Rất cao | Phụ thuộc tuyến tính hoàn hảo: |
| | `sqft_above` | **$\infty$ (inf)** | Rất cao | $\text{sqft\_living} = \text{sqft\_above} + \text{sqft\_basement}$ |
| | `sqft_basement` | **$\infty$ (inf)** | Rất cao | Ma trận $X^T X$ bị suy biến toán học ($\det \approx 0$). |
| | `yr_built`, `sale_year`, `house_age` | **$\infty$ (inf)** | Rất cao | Phụ thuộc tuyến tính hoàn hảo: $\text{house\_age} = \text{sale\_year} - \text{yr\_built}$. |
| | `grade` | $149.29$ | Rất cao | Tương quan rất mạnh với diện tích nhà. |
| | `bathrooms` | $28.58$ | Rất cao | Tương quan cao với số phòng ngủ và diện tích. |
| **Bộ 2 (Indian Urban)** | `Super_Area_SqFt` | **$173.66$** | Rất cao | Hai biến cùng phản ánh diện tích căn hộ, |
| | `Carpet_Area_SqFt` | **$169.02$** | Rất cao | hệ số tương quan tuyến tính $r = 0.98$. |
| | `Bathrooms` | $50.21$ | Rất cao | Tương quan cao với quy mô phòng (`BHK`). |
| | `BHK` | $42.14$ | Rất cao | |

**Hệ quả đối với OLS:** Khi ma trận $X^T X$ chứa các cột phụ thuộc tuyến tính hoặc đa cộng tuyến cao, ma trận nghịch đảo $(X^T X)^{-1}$ sẽ tiệm cận trạng thái suy biến (Singular matrix). Mặc dù OLS vẫn có thể đưa ra dự đoán số học trên tập dữ liệu lớn nhờ thuật toán phân rã SVD/QR, nhưng các hệ số trọng số $\hat{\beta}_j$ trở nên cực kỳ bất ổn định, phương sai ước lượng vọt lên rất cao, làm giảm độ tin cậy và khả năng giải thích của mô hình.

---

## 3.2. Hồi quy điều quy Ridge (L2 Regularization)

Để giải quyết triệt để sự bất ổn định ma trận do đa cộng tuyến gây ra, kỹ thuật điều quy Ridge đưa thêm thành phần phạt chuẩn $L_2$ vào hàm mất mát:
$$\mathcal{L}_{\text{Ridge}}(\beta) = \sum_{i=1}^N \left(z_i - \beta_0 - \sum_{j=1}^p \beta_j x_{ij}\right)^2 + \alpha \sum_{j=1}^p \beta_j^2$$
Nghiệm giải tích của Ridge:
$$\hat{\beta}_{\text{Ridge}} = (X^T X + \alpha I)^{-1} X^T z$$

* **Cơ chế hoạt động:** Thành phần $\alpha I$ ($\alpha > 0$) cộng trực tiếp vào đường chéo chính của ma trận $X^T X$, đảm bảo ma trận luôn khả nghịch tuyệt đối và xác định dương ($\det(X^T X + \alpha I) > 0$).
* **Tinh chỉnh siêu tham số $\alpha$ bằng 5-Fold Cross-Validation:**
  * Tìm kiếm trên không gian logarit: $\alpha \in [10^{-2}, 10^{3}]$ gồm 20 giá trị.
  * **Bộ 1 (King County):** Siêu tham số tối ưu đạt $\alpha^* = 0.01833$.
  * **Bộ 2 (Indian Urban):** Siêu tham số tối ưu đạt $\alpha^* = 0.37927$.
* **Đánh giá:** Ridge co nhỏ độ lớn của các hệ số có phương sai cao về gần 0, giúp kiểm soát hiện tượng đa cộng tuyến giữa `sqft_above` và `sqft_living`, cũng như giữa `Super_Area_SqFt` và `Carpet_Area_SqFt`.

---

## 3.3. Hồi quy điều quy Lasso (L1 Regularization)

Hồi quy Lasso sử dụng thành phần phạt chuẩn $L_1$ dựa trên tổng giá trị tuyệt đối của các trọng số:
$$\mathcal{L}_{\text{Lasso}}(\beta) = \frac{1}{2N}\sum_{i=1}^N \left(z_i - \beta_0 - \sum_{j=1}^p \beta_j x_{ij}\right)^2 + \alpha \sum_{j=1}^p |\beta_j|$$

* **Khả năng chọn lọc đặc trưng (Feature Selection):** Khác với Ridge chỉ co hệ số về tiệm cận 0, hình học vùng ràng buộc góc nhọn của chuẩn $L_1$ cho phép nghiệm tối ưu chạm trực tiếp vào các trục tọa độ, **triệt tiêu chính xác hệ số $\beta_j$ về đúng bằng $0$**.
* **Thực nghiệm chọn lọc đặc trưng của Lasso:**
  * **Bộ 1 (King County) - $\alpha^* = 0.0001$:** Trong tổng số $90$ đặc trưng (sau khi One-Hot biến `zipcode`), Lasso giữ lại $86$ đặc trưng và **triệt tiêu đúng $4$ đặc trưng về 0**:
    1. `num__sqft_basement`: *Lasso đã tự động phát hiện và loại bỏ biến diện tích tầng hầm để giải quyết hiện tượng đa cộng tuyến hoàn hảo với `sqft_living` và `sqft_above`!*
    2. `cat__zipcode_98024`, `cat__zipcode_98070`, `cat__zipcode_98118`: Các mã bưu chính có tác động giá không đáng kể so với mức giá nền.
  * **Bộ 2 (Indian Urban) - $\alpha^* = 0.00016$:** Trong tổng số $28$ đặc trưng sau mã hóa, Lasso giữ lại $25$ đặc trưng và **triệt tiêu $3$ đặc trưng về 0**:
    `cat__City_Chandigarh`, `cat__Property_Type_Apartment`, `cat__Property_Type_Builder Floor`.

---

## 3.4. Kết quả thực nghiệm và Thiết lập mốc cơ sở (Baseline Performance)

Toàn bộ 3 mô hình OLS, Ridge và Lasso được huấn luyện và đánh giá thực nghiệm bằng mã nguồn độc lập `common/models/linear.py`. Các chỉ số được đo lường trên không gian giá trị gốc (USD đối với King County, Lakhs đối với Indian Urban):

### Bảng số liệu thực nghiệm tổng hợp:

| Bộ dữ liệu | Mô hình triển khai | Siêu tham số $\alpha^*$ | 5-Fold CV $R^2$ | 5-Fold CV RMSLE | Test $R^2$ | Test RMSE | Test RMSLE | Test MAE | Test MAPE (%) | Training Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **King County** | **Linear Regression (OLS)** | N/A | $0.7828$ | $0.1834$ | **$0.8717$** | $\$133,412.02$ | **$0.1855$** | $\$74,431.08$ | $13.84\%$ | $0.13\text{s}$ |
| *(Mỹ - USD)* | **Ridge Regression (L2)** | $0.01833$ | $0.7828$ | $0.1834$ | **$0.8717$** | $\$133,409.32$ | **$0.1855$** | $\$74,431.32$ | $13.84\%$ | $2.75\text{s}$ |
| | **Lasso Regression (L1)** | $0.00010$ | $0.7853$ | $0.1840$ | **$0.8716$** | $\$133,478.56$ | **$0.1862$** | $\$74,716.70$ | $13.92\%$ | $57.02\text{s}$ |
| **Indian Urban** | **Linear Regression (OLS)** | N/A | $0.7551$ | $0.3148$ | **$0.7261$** | $78.65\text{ L}$ | **$0.3154$** | $35.54\text{ L}$ | $25.97\%$ | $0.32\text{s}$ |
| *(Ấn Độ - Lakhs)*| **Ridge Regression (L2)** | $0.37927$ | $0.7551$ | $0.3148$ | **$0.7261$** | $78.65\text{ L}$ | **$0.3154$** | $35.54\text{ L}$ | $25.97\%$ | $4.70\text{s}$ |
| | **Lasso Regression (L1)** | $0.00016$ | $0.7553$ | $0.3148$ | **$0.7263$** | $78.62\text{ L}$ | **$0.3154$** | $35.54\text{ L}$ | $25.97\%$ | $2.09\text{s}$ |

---

### Phân tích và Nhận xét kết quả nhóm Baseline:
1. **Hiệu năng ấn tượng của mô hình tuyến tính có biến đổi Log (đối chứng Không Log vs Có Log):**
   * Thực nghiệm đối chứng trực tiếp trên cùng mô hình Ridge (chi tiết tại `results/improvements_log_ablation.csv`) cho thấy nếu huấn luyện trên thang giá gốc (không biến đổi log), King County chỉ đạt $R^2 = 0.8129$ ($\text{MAPE} = 20.30\%$, phát sinh **16 dự đoán giá âm**), còn Indian Urban chỉ đạt $R^2 = 0.6337$ ($\text{MAPE} = 60.93\%$, phát sinh **1,521 dự đoán giá âm**).
   * Khi áp dụng phép biến đổi $\ln(1+y)$, trên Bộ 1 (King County) nhóm mô hình tuyến tính nhảy vọt lên **$R^2 = 0.8717$**, **$\text{RMSLE} = 0.1855$**, **$\text{MAPE} = 13.84\%$**; trên Bộ 2 (Indian Urban) tăng lên **$R^2 = 0.7261$**, $\text{RMSLE} = 0.3154$, $\text{MAPE} = 25.97\%$, đồng thời triệt tiêu $100\%$ dự đoán giá âm.
2. **Sự tương đồng giữa OLS, Ridge và Lasso:**
   * Do kích thước mẫu dữ liệu huấn luyện rất lớn ($N = 17,291$ ở Bộ 1 và $N = 63,973$ ở Bộ 2) trong khi số lượng đặc trưng tương đối khiêm tốn ($p < 100$), thông tin thống kê từ dữ liệu lấn át thành phần phạt điều quy, khiến giá trị $\alpha^*$ tối ưu tìm được khá nhỏ ($\alpha \approx 10^{-2}$ đến $10^{-4}$). Do đó, hiệu năng dự đoán giữa OLS, Ridge và Lasso là gần như tương đương nhau.
   * Tuy nhiên, **Lasso mang lại giá trị giải thích vượt trội** khi tinh giản bớt các đặc trưng đa cộng tuyến (như triệt tiêu `sqft_basement`) mà không làm suy giảm độ chính xác của mô hình.
3. **Mốc quy chiếu chuẩn (Benchmark):**
   * Kết quả $R^2 \approx 0.87$ (Bộ 1) và $R^2 \approx 0.73$ (Bộ 2) chính thức thiết lập mốc cơ sở vững chắc để nhóm đánh giá xem các mô hình phi tuyến tính phức tạp tiếp theo (Decision Tree, Random Forest ở Chương 4 và MLP, XGBoost ở Chương 5) có thực sự vượt trội hơn nhóm tuyến tính hay không.
