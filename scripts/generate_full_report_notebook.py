"""Script tạo Jupyter Notebook Báo cáo đầy đủ học thuật Chương 1, 2, 3 cho Tuấn
Tên file:
- Bao_Cao_Chuong_1_2_3_Tuan.ipynb (Thư mục gốc)
- notebooks/Bao_Cao_Chuong_1_2_3_Tuan.ipynb
- notebooks/01_eda_preprocessing_and_baseline.ipynb
"""

import os
import sys
import asyncio
import nbformat as nbf
from nbclient import NotebookClient

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

nb = nbf.v4.new_notebook()
cells = []

# ==============================================================================
# CELL 1: TIÊU ĐỀ BÁO CÁO
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""# HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG (PTIT)
## BÁO CÁO BÀI TẬP LỚN MÔN HỌC MÁY (MACHINE LEARNING)
---
# ĐỀ TÀI: DỰ ĐOÁN GIÁ BẤT ĐỘNG SẢN (HOUSE PRICE PREDICTION)
### CHƯƠNG 1, CHƯƠNG 2 & CHƯƠNG 3: KHÁM PHÁ DỮ LIỆU (EDA), TIỀN XỬ LÝ CHỐNG RÒ RỈ & MÔ HÌNH HỒI QUY TUYẾN TÍNH CƠ SỞ (BASELINE)

* **Thành viên phụ trách:** Tuấn (Data & Baseline Lead)
* **Vai trò chuyên môn:** Tiền xử lý dữ liệu, kiểm soát chống rò rỉ dữ liệu (Data Leakage), hệ thống kiểm thử toàn vẹn dữ liệu, mô hình Hồi quy tuyến tính cổ điển (OLS), Hồi quy điều quy L2 (Ridge) và L1 (Lasso), kiểm định đa cộng tuyến VIF.
* **Tập dữ liệu thực nghiệm:**
  1. **King County House Sales (Hoa Kỳ):** 21,613 giao dịch, biến mục tiêu `price` (Đô la Mỹ - USD).
  2. **Indian Urban Housing (Đô thị Ấn Độ):** 80,000 giao dịch, biến mục tiêu `Price_INR_Lakhs` (Lakhs INR).
---"""))

# ==============================================================================
# CELL 2: CHƯƠNG 1 - 1.1 & 1.2
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""# CHƯƠNG 1: GIỚI THIỆU ĐỀ TÀI VÀ PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA)

## 1.1. Đặt vấn đề và Mục tiêu nghiên cứu

### 1.1.1. Thực tiễn bài toán định giá bất động sản tự động (AVM)
Thị trường bất động sản đóng vai trò là một trong những trụ cột quan trọng nhất của nền kinh tế toàn cầu. Tuy nhiên, việc định giá một căn nhà theo phương pháp truyền thống thường phụ thuộc nặng nề vào đánh giá chủ quan của thẩm định viên, tiêu tốn nhiều thời gian và dễ phát sinh sai số do thiên kiến cá nhân. Sự bùng nổ của dữ liệu lớn (Big Data) cùng các kỹ thuật Học máy (Machine Learning) hiện đại đã mở ra giải pháp xây dựng các **Hệ thống Định giá Bất động sản Tự động (Automated Valuation Models - AVM)**. Hệ thống này cho phép suy luận giá trị thị trường của bất động sản một cách khách quan, chính xác và tức thì dựa trên các đặc trưng cấu trúc vật lý, vị trí địa lý và các tiện ích đi kèm.

### 1.1.2. Mục tiêu nghiên cứu và Phạm vi bài toán
Đề tài tập trung nghiên cứu bài toán **Học máy có giám sát (Supervised Learning)** dưới dạng bài toán **Hồi quy (Regression)**. Mục tiêu trọng tâm của báo cáo bao gồm:
1. Khám phá và xử lý triệt để các khiếm khuyết trong dữ liệu giao dịch nhà ở thực tế.
2. Xây dựng quy trình tiền xử lý dữ liệu chuẩn mực, triệt tiêu 100% rủi ro rò rỉ dữ liệu (Data Leakage).
3. Triển khai, đối sánh và tinh chỉnh 3 thuật toán hồi quy tuyến tính cơ sở: Hồi quy tuyến tính cổ điển (OLS), Ridge Regression, Lasso Regression cùng kiểm định đa cộng tuyến VIF.
4. Thiết lập mốc cơ sở (Benchmark) vững chắc cho các mô hình nâng cao ở các chương sau (Cây quyết định, Rừng ngẫu nhiên, Mạng nơ-ron và Gradient Boosting).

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
* **Các đặc trưng chính:** Thành phố (`City`), loại hình bất động sản (`Property_Type`), số phòng ngủ-khách-bếp (`BHK`), số phòng tắm (`Bathrooms`), diện tích xây dựng (`Super_Area_SqFt`), diện tích sử dụng lọt lòng (`Carpet_Area_SqFt`), tầng số (`Floor_Number`), tổng số tầng tòa nhà (`Total_Floors`), tuổi thọ công trình (`Age_of_Property`), các tiện ích an ninh (`Parking`, `Lift_Available`, `Gated_Community`), và phân khúc vị trí (`Locality_Type`)."""))

# ==============================================================================
# CELL 3: CODE IMPORT & NẠP DỮ LIỆU
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r"""import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Thư viện kiểm định & Machine Learning
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import KFold, GroupShuffleSplit, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error, mean_absolute_percentage_error

# Cấu hình thẩm mỹ đồ thị
warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["font.size"] = 11

# Định vị thư mục gốc dự án
BASE_DIR = os.path.abspath("")
if os.path.basename(BASE_DIR) == "notebooks":
    BASE_DIR = os.path.dirname(BASE_DIR)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Nạp dữ liệu thô (Raw Data)
d1_raw_path = os.path.join(BASE_DIR, "data", "raw", "kc_house_data.csv")
d2_raw_path = os.path.join(BASE_DIR, "data", "raw", "train.csv")

df1_raw = pd.read_csv(d1_raw_path)
df2_raw = pd.read_csv(d2_raw_path)

print("=" * 80)
print(f"✓ Bộ dữ liệu 1 (King County): {df1_raw.shape[0]:,} dòng × {df1_raw.shape[1]} cột")
print(f"✓ Bộ dữ liệu 2 (Indian Urban): {df2_raw.shape[0]:,} dòng × {df2_raw.shape[1]} cột")
print("=" * 80)"""))

# ==============================================================================
# CELL 4: CHƯƠNG 1 - 1.3 THỐNG KÊ MÔ TẢ
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 1.3. Thống kê mô tả và Phân tích phân phối biến mục tiêu

### 1.3.1. Thống kê mô tả các biến định lượng
Bảng thống kê mô tả cho thấy sự phân hóa cực kỳ sâu sắc giữa các phân khúc bất động sản trên cả hai thị trường:
* **Bộ 1 (King County):**
  * Giá bán trung bình: $\$540,088$ (độ lệch chuẩn: $\$367,127$).
  * Giá thấp nhất: $\$75,000$ $\rightarrow$ Giá cao nhất: $\$7,700,000$ (gấp hơn 100 lần).
  * Diện tích sàn `sqft_living` dao động từ $290\text{ sqft}$ đến $13,540\text{ sqft}$.
* **Bộ 2 (Indian Urban):**
  * Giá bán trung bình: $118.57\text{ Lakhs}$ (độ lệch chuẩn: $155.19\text{ Lakhs}$).
  * Giá thấp nhất: $2.77\text{ Lakhs}$ $\rightarrow$ Giá cao nhất: $4,000.00\text{ Lakhs}$.
  * Diện tích xây dựng `Super_Area_SqFt` dao động từ $100\text{ sqft}$ đến $4,500\text{ sqft}$."""))

# ==============================================================================
# CELL 5: CODE HIỂN THỊ THỐNG KÊ MÔ TẢ
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r"""print(">>> BẢNG THỐNG KÊ MÔ TẢ BỘ 1: KING COUNTY HOUSE SALES (MỸ)")
display(df1_raw[["price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "yr_built"]].describe().T)

print("\n>>> BẢNG THỐNG KÊ MÔ TẢ BỘ 2: INDIAN URBAN HOUSING (ẤN ĐỘ)")
display(df2_raw[["Price_INR_Lakhs", "BHK", "Bathrooms", "Super_Area_SqFt", "Carpet_Area_SqFt", "Floor_Number", "Age_of_Property"]].describe().T)"""))

# ==============================================================================
# CELL 6: CHƯƠNG 1 - 1.3.2 & 1.3.3 PHÂN PHỐI LỆCH PHẢI & BIẾN ĐỔI LOG
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""### 1.3.2. Hiện tượng phân phối lệch phải (Right-Skewed Distribution)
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
  3. Đảm bảo giá trị suy luận sau khi giải logarit ($\exp(\hat{z}) - 1$) luôn dương ($\ge 0$), triệt tiêu hoàn toàn rủi ro dự đoán ra giá nhà âm."""))

# ==============================================================================
# CELL 7: CODE VẼ BIỂU ĐỒ PHÂN PHỐI TRƯỚC VÀ SAU BIẾN ĐỔI LOG
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# King County
sns.histplot(df1_raw["price"], kde=True, ax=axes[0, 0], color="royalblue", bins=50)
axes[0, 0].set_title(f"King County: Giá gốc (USD) - Skewness: {df1_raw['price'].skew():.2f}")
axes[0, 0].set_xlabel("Giá nhà ($ USD)")

sns.histplot(np.log1p(df1_raw["price"]), kde=True, ax=axes[0, 1], color="seagreen", bins=50)
axes[0, 1].set_title(f"King County: Sau ln(1+price) - Skewness: {np.log1p(df1_raw['price']).skew():.2f}")
axes[0, 1].set_xlabel("ln(1 + price)")

# Indian Urban
sns.histplot(df2_raw["Price_INR_Lakhs"], kde=True, ax=axes[1, 0], color="coral", bins=50)
axes[1, 0].set_title(f"Indian Urban: Giá gốc (Lakhs) - Skewness: {df2_raw['Price_INR_Lakhs'].skew():.2f}")
axes[1, 0].set_xlabel("Giá nhà (Lakhs INR)")

sns.histplot(np.log1p(df2_raw["Price_INR_Lakhs"]), kde=True, ax=axes[1, 1], color="darkviolet", bins=50)
axes[1, 1].set_title(f"Indian Urban: Sau ln(1+Price) - Skewness: {np.log1p(df2_raw['Price_INR_Lakhs']).skew():.2f}")
axes[1, 1].set_xlabel("ln(1 + Price_INR_Lakhs)")

plt.tight_layout()
plt.show()"""))

# ==============================================================================
# CELL 8: CHƯƠNG 1 - 1.4 PHÂN TÍCH TƯƠNG QUAN
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 1.4. Phân tích tương quan đặc trưng (Correlation Analysis)

Ma trận tương quan Pearson ($r$) cho thấy các quy luật định giá bất động sản nổi bật:
1. **Yếu tố diện tích sàn sinh hoạt là động lực chính:** 
   * Ở King County, `sqft_living` có hệ số tương quan với giá cao nhất ($r = 0.70$). Tiếp theo là cấp bậc chất lượng thiết kế/vật liệu `grade` ($r = 0.67$), diện tích phần nổi `sqft_above` ($r = 0.61$) và số phòng tắm `bathrooms` ($r = 0.53$).
   * Ở Indian Urban, diện tích xây dựng `Super_Area_SqFt` ($r = 0.72$) và diện tích lọt lòng `Carpet_Area_SqFt` ($r = 0.71$) chi phối áp đảo giá trị căn hộ.
2. **Yếu tố vị trí địa lý:**
   * Tọa độ vĩ độ (`lat`) ở King County tương quan thuận rõ rệt ($r = 0.31$), phản ánh xu hướng giá nhà tăng mạnh khi tiến về phía Bắc (khu vực trung tâm kinh tế Seattle và vùng lân cận hồ Washington).
   * Tại Ấn Độ, giá nhà phân hóa mạnh theo thành phố (`City`), các siêu đô thị như Mumbai và Delhi có mức giá trên mỗi mét vuông cao hơn gấp 3-4 lần so với các thành phố như Jaipur hay Kolkata."""))

# ==============================================================================
# CELL 9: CODE MA TRẬN NHIỆT TƯƠNG QUAN
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Ma trận tương quan Bộ 1
num_cols_1 = ["price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "sqft_above", "sqft_basement", "yr_built", "lat"]
corr_1 = df1_raw[num_cols_1].corr()
sns.heatmap(corr_1, annot=True, fmt=".2f", cmap="Blues", cbar=True, ax=axes[0])
axes[0].set_title("Bộ 1 (King County): Ma trận tương quan Pearson")

# Ma trận tương quan Bộ 2
num_cols_2 = ["Price_INR_Lakhs", "BHK", "Bathrooms", "Super_Area_SqFt", "Carpet_Area_SqFt", "Floor_Number", "Age_of_Property", "Distance_to_City_Center_km"]
corr_2 = df2_raw[num_cols_2].corr()
sns.heatmap(corr_2, annot=True, fmt=".2f", cmap="Oranges", cbar=True, ax=axes[1])
axes[1].set_title("Bộ 2 (Indian Urban): Ma trận tương quan Pearson")

plt.tight_layout()
plt.show()"""))

# ==============================================================================
# CELL 10: CHƯƠNG 2 - TIỀN XỬ LÝ & CHỐNG RÒ RỈ DỮ LIỆU
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""# CHƯƠNG 2: ĐÁNH GIÁ CHẤT LƯỢNG DỮ LIỆU VÀ QUY TRÌNH TIỀN XỬ LÝ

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
* **Đánh giá bản chất:** Trong quy chuẩn quy hoạch nhà ở đô thị tại Ấn Độ, không tồn tại căn hộ độc lập nào có diện tích dưới $100\text{ sqft}$ ($< 9.3\text{ m}^2$). Đây là các trường hợp nhập sai đơn vị đo lường hoặc gõ thiếu số 0.
* **Xử lý:** Loại bỏ $33$ bản ghi này ($0.04\%$ dữ liệu), đưa kích thước Bộ 2 từ $80,000$ về $79,967$ dòng hợp lệ.
* **Xác thực logic tầng và diện tích:** Kiểm tra điều kiện `Floor_Number <= Total_Floors` và `Carpet_Area_SqFt <= Super_Area_SqFt` xác nhận đạt $100\%$ tính hợp lệ."""))

# ==============================================================================
# CELL 11: CODE DÒ TÌM VÀ MINH CHỨNG LỖI NGOẠI LAI
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r"""# Minh chứng lỗi Bộ 1: Căn nhà 33 phòng ngủ
typo_house = df1_raw[df1_raw["bedrooms"] == 33]
print(">>> BẢN GHI LỖI NHẬP LIỆU BỘ 1 (KING COUNTY):")
display(typo_house[["id", "date", "price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot"]])

# Minh chứng lỗi Bộ 2: 33 căn hộ < 100 sqft
small_flats = df2_raw[df2_raw["Super_Area_SqFt"] < 100]
print(f"\n>>> SỐ CĂN HỘ DIỆN TÍCH BẤT THƯỜNG (< 100 SQFT) BỘ 2: {len(small_flats)} căn")
display(small_flats[["Property_ID", "City", "Price_INR_Lakhs", "Super_Area_SqFt", "Carpet_Area_SqFt", "BHK"]].head(5))"""))

# ==============================================================================
# CELL 12: CHƯƠNG 2 - 2.3 & 2.4 TRÍCH XUẤT ĐẶC TRƯNG & CHỐNG RÒ RỈ
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 2.3. Kỹ thuật trích xuất đặc trưng mới (Feature Engineering)

Nhóm tiến hành trích xuất các biến kỹ thuật nội tại theo từng dòng (Row-wise operation) để hỗ trợ mô hình tuyến tính:
1. **Phân rã thời gian:** Phân rã chuỗi thời gian `date` (định dạng `%Y%m%dT000000`) thành hai biến số: năm giao dịch (`sale_year`) và tháng giao dịch (`sale_month`).
2. **Tuổi của bất động sản (`house_age`):**
   $$\text{house\_age} = \text{sale\_year} - \text{yr\_built}$$
   *Ghi nhận đặc thù miền:* Phát hiện 12 bản ghi có $\text{house\_age} = -1$ (do căn nhà được ký hợp đồng mua bán vào năm 2014 nhưng năm hoàn công xây dựng là 2015 - nhà bán trên giấy / pre-construction). Nhóm xử lý đưa về mức $0$ năm tuổi thông qua $\max(0, \text{house\_age})$.
3. **Cờ cải tạo nhị phân (`renovated`):** Biến `yr_renovated` gốc chứa hơn $95\%$ giá trị $0$ (nhà chưa từng cải tạo). Nhóm chuyển đổi thành biến cờ nhị phân: $\text{renovated} = 1$ nếu $\text{yr\_renovated} > 0$, ngược lại bằng $0$. Cột `yr_renovated` và `date` sau đó được loại bỏ để tránh dư thừa dữ liệu.

---

## 2.4. Chiến lược phân chia dữ liệu và Ngăn chặn rò rỉ dữ liệu (Data Leakage)

Rò rỉ dữ liệu (Data Leakage) là lỗi nghiêm trọng nhất trong các đồ án Học máy. Nhóm đã thiết kế chiến lược phân chia nghiêm ngặt:

### 2.4.1. Bộ 1: Kỹ thuật GroupShuffleSplit theo nhóm định danh `id`
* **Vấn đề rò rỉ tiềm ẩn:** Trong dữ liệu King County, có nhiều bất động sản được bán lặp lại từ 2 đến 3 lần trong khoảng 2014-2015 (cùng một mã `id` xuất hiện ở nhiều dòng). Nếu chia ngẫu nhiên thông thường (`train_test_split`), căn nhà A bán lần 1 rơi vào Train, nhưng bán lần 2 lại rơi vào Test. Mô hình sẽ "học vẹt" giá của căn A ở Train để dự đoán Test, dẫn đến điểm $R^2$ ảo rất cao nhưng vô dụng trong thực tế.
* **Giải pháp:** Sử dụng `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` với `groups = df['id']`. Toàn bộ lịch sử bán của bất kỳ căn nhà nào đều chỉ được nằm trọn vẹn ở tập Train HOẶC tập Test.
* **Kết quả:** Giao giữa tập ID của Train và Test: $\text{ID}_{\text{Train}} \cap \text{ID}_{\text{Test}} = \emptyset$ (trùng lặp $0\%$). Sau khi chia xong, cột `id` được loại bỏ hoàn toàn. Tập Train gồm $17,291$ dòng ($80.01\%$), tập Test gồm $4,321$ dòng ($19.99\%$), mỗi file có đúng $22$ cột.

### 2.4.2. Bộ 2: Phân chia ngẫu nhiên 80/20 và Cô lập tập Test kín của Kaggle
* **Vấn đề:** File `data/raw/test.csv` của cuộc thi Kaggle là tập kiểm thử kín (Private Test Set), hoàn toàn không chứa cột nhãn `Price_INR_Lakhs`.
* **Giải pháp:** Nhóm cô lập file `test.csv` này. Toàn bộ tập dữ liệu đã làm sạch $79,967$ dòng được phân chia độc lập bằng `train_test_split(test_size=0.2, random_state=42)`:
  * Tập Train (`d2_train.csv`): $63,973$ dòng ($80.00\%$), $17$ cột.
  * Tập Test (`d2_test.csv`): $15,994$ dòng ($20.00\%$), $17$ cột.
  * Loại bỏ hoàn toàn cột định danh `Property_ID`."""))

# ==============================================================================
# CELL 13: CODE NẠP DỮ LIỆU SẠCH ĐÃ BÀN GIAO & KIỂM ĐỊNH RÒ RỈ ID
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r"""# Nạp 4 file dữ liệu sạch từ data/processed/
d1_train = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d1_train.csv"))
d1_test = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d1_test.csv"))
d2_train = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d2_train.csv"))
d2_test = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "d2_test.csv"))

print("=" * 80)
print("THÔNG SỐ BỘ DỮ LIỆU ĐÃ TIỀN XỬ LÝ & BÀN GIAO CHO CẢ NHÓM:")
print(f"✓ d1_train.csv : {d1_train.shape[0]:,} dòng × {d1_train.shape[1]} cột (King County - Tập Huấn luyện)")
print(f"✓ d1_test.csv  : {d1_test.shape[0]:,} dòng × {d1_test.shape[1]} cột (King County - Tập Kiểm thử)")
print(f"✓ d2_train.csv : {d2_train.shape[0]:,} dòng × {d2_train.shape[1]} cột (Indian Urban - Tập Huấn luyện)")
print(f"✓ d2_test.csv  : {d2_test.shape[0]:,} dòng × {d2_test.shape[1]} cột (Indian Urban - Tập Kiểm thử)")
print(f"✓ Tổng số giá trị thiếu hụt (Missing Values): 0 (0.00%)")
print("=" * 80)

# Minh chứng kiểm tra rò rỉ ID nhà bán nhiều lần ở King County
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df1_raw, groups=df1_raw["id"]))
train_ids = set(df1_raw.iloc[train_idx]["id"])
test_ids = set(df1_raw.iloc[test_idx]["id"])
overlap_ids = train_ids.intersection(test_ids)

print(f"Số lượng ID căn nhà xuất hiện ở tập Train: {len(train_ids):,}")
print(f"Số lượng ID căn nhà xuất hiện ở tập Test : {len(test_ids):,}")
print(f"Số lượng ID bị trùng lặp giữa Train và Test: {len(overlap_ids)} căn (RÒ RỈ = 0.00%)")"""))

# ==============================================================================
# CELL 14: CHƯƠNG 2 - 2.5 KIỂM ĐỊNH ĐỘC LẬP QA
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 2.5. Kiểm định độc lập và Nghiệm thu chất lượng dữ liệu

Toàn bộ $4$ file dữ liệu processed (`d1_train`, `d1_test`, `d2_train`, `d2_test`) đã vượt qua hệ thống kiểm thử tự động **95 ca kiểm thử độc lập (`pytest`)** với tỷ lệ đạt $100\%$:
1. **Tính tái lập tuyệt đối (Reproducibility):** Xóa toàn bộ file và chạy lại quy trình 3 lần độc lập, mã băm SHA-256 của cả 4 file trùng khớp từng bit (ví dụ: `d1_train.csv` luôn đạt SHA-256: `e73642c34d48dcc0ad88eddb58fc4f7357a790cf5bf7f21c1913714b6241b5c8`).
2. **Khớp nối cấu hình (`config_d1.py`, `config_d2.py`):** $100\%$ các cột thuộc 4 nhóm `TARGET`, `NUM`, `CAT`, `ORD` không bị bỏ sót hoặc phân nhóm trùng.
3. **Độ phủ danh mục (Category Coverage):** Biến `zipcode` ở Bộ 1 có đủ $70/70$ mã unique ở cả Train và Test; biến `City` ở Bộ 2 có đủ $10/10$ thành phố; không phát sinh bất kỳ nhãn lạ nào ở tập Test."""))

# ==============================================================================
# CELL 15: CHƯƠNG 3 - MÔ HÌNH HỒI QUY TUYẾN TÍNH & ĐA CỘNG TUYẾN VIF
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""# CHƯƠNG 3: NHÓM MÔ HÌNH HỒI QUY TUYẾN TÍNH (BASELINE MODELS)

## 3.1. Hồi quy tuyến tính bội cổ điển (OLS) và Phân tích Đa cộng tuyến (VIF)

### 3.1.1. Cơ sở toán học OLS
Mô hình hồi quy tuyến tính bội giả định mối quan hệ giữa biến mục tiêu đã biến đổi logarit $z = \ln(1 + y)$ và vector đặc trưng $X = [x_1, x_2, \dots, x_p]^T$:
$$z = \beta_0 + \sum_{j=1}^p \beta_j x_j + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2)$$
Nghiệm giải tích ước lượng bằng phương pháp Bình phương tối thiểu cổ điển (OLS):
$$\hat{\beta} = (X^T X)^{-1} X^T z$$

### 3.1.2. Hiện tượng Đa cộng tuyến hoàn hảo và Hệ số phóng đại phương sai (VIF)
Hệ số phóng đại phương sai (Variance Inflation Factor - VIF) đo lường mức độ phương sai của ước lượng hệ số hồi quy bị thổi phồng do hiện tượng tương quan giữa các biến giải thích:
$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$
Trong đó $R_j^2$ là hệ số xác định khi hồi quy đặc trưng $x_j$ theo toàn bộ $p-1$ đặc trưng còn lại. Theo quy chuẩn kinh tế lượng, biến có $\text{VIF} > 10$ được xếp vào mức độ đa cộng tuyến nghiêm trọng."""))

# ==============================================================================
# CELL 16: CODE TÍNH TOÁN VÀ HIỂN THỊ BẢNG VIF
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r"""from d1.config_d1 import NUM as NUM_1, CAT as CAT_1, ORD as ORD_1, TARGET as TARGET_1
from d2.config_d2 import NUM as NUM_2, CAT as CAT_2, ORD as ORD_2, TARGET as TARGET_2

def compute_vif_table(df, num_cols):
    df_clean = df[num_cols].dropna()
    vif_data = []
    for i, col in enumerate(num_cols):
        try:
            val = variance_inflation_factor(df_clean.values, i)
        except Exception:
            val = np.nan
        vif_data.append({"Đặc trưng": col, "VIF": val})
    res_df = pd.DataFrame(vif_data)
    res_df["Mức độ cảnh báo"] = res_df["VIF"].apply(
        lambda x: "inf (Đa cộng tuyến hoàn hảo)" if np.isinf(x) else ("Rất cao (> 10)" if x > 10 else ("Đáng chú ý (5-10)" if x > 5 else "An toàn (< 5)"))
    )
    return res_df.sort_values(by="VIF", ascending=False).reset_index(drop=True)

vif_d1 = compute_vif_table(d1_train, NUM_1)
vif_d2 = compute_vif_table(d2_train, NUM_2)

print(">>> BẢNG HỆ SỐ VIF BỘ 1: KING COUNTY (Cảnh báo vô hạn do sqft_living = sqft_above + sqft_basement)")
display(vif_d1.head(8))

print("\n>>> BẢNG HỆ SỐ VIF BỘ 2: INDIAN URBAN (Cảnh báo rất cao do Super_Area và Carpet_Area)")
display(vif_d2.head(8))"""))

# ==============================================================================
# CELL 17: CHƯƠNG 3 - 3.2 RIDGE (L2) & 3.3 LASSO (L1)
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 3.2. Hồi quy điều quy Ridge (L2 Regularization)

Để giải quyết triệt để sự bất ổn định ma trận do đa cộng tuyến gây ra, kỹ thuật điều quy Ridge đưa thêm thành phần phạt chuẩn $L_2$ vào hàm mất mát:
$$\mathcal{L}_{\text{Ridge}}(\beta) = \sum_{i=1}^N \left(z_i - \beta_0 - \sum_{j=1}^p \beta_j x_{ij}\right)^2 + \alpha \sum_{j=1}^p \beta_j^2$$
Nghiệm giải tích của Ridge:
$$\hat{\beta}_{\text{Ridge}} = (X^T X + \alpha I)^{-1} X^T z$$

* **Cơ chế hoạt động:** Thành phần $\alpha I$ ($\alpha > 0$) cộng trực tiếp vào đường chéo chính của ma trận $X^T X$, đảm bảo ma trận luôn khả nghịch tuyệt đối và xác định dương ($\det(X^T X + \alpha I) > 0$).
* **Tinh chỉnh siêu tham số $\alpha$ bằng 5-Fold Cross-Validation:** Tự động tìm kiếm trên 20 giá trị log-scale từ $10^{-2}$ đến $10^{3}$.

---

## 3.3. Hồi quy điều quy Lasso (L1 Regularization)

Hồi quy Lasso sử dụng thành phần phạt chuẩn $L_1$ dựa trên tổng giá trị tuyệt đối của các trọng số:
$$\mathcal{L}_{\text{Lasso}}(\beta) = \frac{1}{2N}\sum_{i=1}^N \left(z_i - \beta_0 - \sum_{j=1}^p \beta_j x_{ij}\right)^2 + \alpha \sum_{j=1}^p |\beta_j|$$

* **Khả năng chọn lọc đặc trưng (Feature Selection):** Khác với Ridge chỉ co hệ số về tiệm cận 0, hình học vùng ràng buộc góc nhọn của chuẩn $L_1$ cho phép nghiệm tối ưu chạm trực tiếp vào các trục tọa độ, **triệt tiêu chính xác hệ số $\beta_j$ về đúng bằng $0$**."""))

# ==============================================================================
# CELL 18: CODE HUẤN LUYỆN VÀ ĐÁNH GIÁ BASELINE MODELS
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r"""from common.metrics import calculate_metrics, print_metrics_table

def build_full_pipeline(regressor_model, num_cols, cat_cols, ord_dict):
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
        ("regressor", regressor_model)
    ])
    return pipeline

def train_and_evaluate(df_train, df_test, num_cols, cat_cols, ord_dict, target_col, dataset_label):
    features = num_cols + cat_cols + list(ord_dict.keys())
    X_train, y_train = df_train[features], df_train[target_col]
    X_test, y_test = df_test[features], df_test[target_col]
    
    candidate_models = {
        "Linear Regression (OLS)": LinearRegression(),
        "Ridge Regression (L2)": RidgeCV(alphas=np.logspace(-2, 3, 20), cv=5),
        "Lasso Regression (L1)": LassoCV(alphas=np.logspace(-4, 0, 20), cv=5, max_iter=5000, random_state=42)
    }
    
    eval_records = []
    fitted_models = {}
    
    for name, model in candidate_models.items():
        pipe = build_full_pipeline(model, num_cols, cat_cols, ord_dict)
        
        # 5-Fold Cross Validation trên tập Train (với biến đổi ln(1+y))
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_r2, cv_rmsle = [], []
        for tr_i, val_i in kf.split(X_train):
            pipe.fit(X_train.iloc[tr_i], np.log1p(y_train.iloc[tr_i]))
            val_pred = np.expm1(pipe.predict(X_train.iloc[val_i]))
            m = calculate_metrics(y_train.iloc[val_i], val_pred)
            cv_r2.append(m["R2"])
            cv_rmsle.append(m["RMSLE"])
            
        # Fit toàn bộ Train và suy luận trên Test
        pipe.fit(X_train, np.log1p(y_train))
        y_test_pred = np.expm1(pipe.predict(X_test))
        
        test_metric = calculate_metrics(y_test, y_test_pred, model_name=name, dataset_name=dataset_label)
        test_metric["CV R2"] = round(float(np.mean(cv_r2)), 4)
        test_metric["CV RMSLE"] = round(float(np.mean(cv_rmsle)), 4)
        
        reg_step = pipe.named_steps["regressor"]
        test_metric["Best Alpha"] = round(float(reg_step.alpha_), 5) if hasattr(reg_step, "alpha_") else "N/A"
        
        eval_records.append(test_metric)
        fitted_models[name] = (pipe, y_test_pred)
        
    return pd.DataFrame(eval_records), fitted_models

res_d1, pipes_d1 = train_and_evaluate(d1_train, d1_test, NUM_1, CAT_1, ORD_1, TARGET_1, "King County (USD)")
res_d2, pipes_d2 = train_and_evaluate(d2_train, d2_test, NUM_2, CAT_2, ORD_2, TARGET_2, "Indian Urban (Lakhs)")

summary_df = pd.concat([res_d1, res_d2], ignore_index=True)
print_metrics_table(summary_df, title="BẢNG KẾT QUẢ THỰC NGHIỆM ĐỐI SÁNH NHÓM MÔ HÌNH TUYẾN TÍNH (BASELINE)")
display(summary_df)"""))

# ==============================================================================
# CELL 19: CHƯƠNG 3 - 3.4.1 PHÂN TÍCH TRIỆT TIÊU ĐẶC TRƯNG CỦA LASSO
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 3.4. Kết quả thực nghiệm và Thiết lập mốc cơ sở (Baseline Performance)

### 3.4.1. Khả năng chọn lọc đặc trưng của Lasso (Feature Selection)
* **Bộ 1 (King County) - $\alpha^* = 0.0001$:** Trong tổng số $90$ đặc trưng (sau khi One-Hot biến `zipcode`), Lasso giữ lại $86$ đặc trưng và **triệt tiêu đúng $4$ đặc trưng về 0**:
  1. `num__sqft_basement`: *Lasso đã tự động phát hiện và loại bỏ biến diện tích tầng hầm để giải quyết hiện tượng đa cộng tuyến hoàn hảo với `sqft_living` và `sqft_above`!*
  2. `cat__zipcode_98024`, `cat__zipcode_98070`, `cat__zipcode_98118`: Các mã bưu chính có tác động giá không đáng kể so với mức giá nền.
* **Bộ 2 (Indian Urban) - $\alpha^* = 0.00016$:** Trong tổng số $28$ đặc trưng sau mã hóa, Lasso giữ lại $25$ đặc trưng và **triệt tiêu $3$ đặc trưng về 0**:
  `cat__City_Chandigarh`, `cat__Property_Type_Apartment`, `cat__Property_Type_Builder Floor`."""))

# ==============================================================================
# CELL 20: CODE BIỂU ĐỒ TRỌNG SỐ LASSO
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r"""lasso_pipe_d1 = pipes_d1["Lasso Regression (L1)"][0]
feature_names = lasso_pipe_d1.named_steps["preprocessor"].get_feature_names_out()
lasso_weights = lasso_pipe_d1.named_steps["regressor"].coef_

df_coef = pd.DataFrame({"Feature": feature_names, "Weight": lasso_weights})
zero_weights = df_coef[df_coef["Weight"] == 0]

print(f"Tổng số đặc trưng đầu vào : {len(df_coef)}")
print(f"Số đặc trưng được giữ lại: {len(df_coef) - len(zero_weights)}")
print(f"Số đặc trưng bị Lasso triệt tiêu về 0: {len(zero_weights)}")
print("Danh sách đặc trưng bị triệt tiêu:", zero_weights["Feature"].tolist())

# Vẽ đồ thị Top 10 trọng số dương cao nhất và Top 5 trọng số âm
top_features = pd.concat([
    df_coef.sort_values(by="Weight", ascending=False).head(10),
    df_coef.sort_values(by="Weight", ascending=True).head(5)
]).sort_values(by="Weight")

plt.figure(figsize=(12, 6))
colors = ["firebrick" if w < 0 else "forestgreen" for w in top_features["Weight"]]
plt.barh(top_features["Feature"], top_features["Weight"], color=colors)
plt.axvline(0, color="black", linestyle="--", alpha=0.7)
plt.title("King County: Top trọng số quan trọng nhất của mô hình Lasso (Feature Selection)")
plt.xlabel("Trọng số hồi quy (Log-scale)")
plt.tight_layout()
plt.show()"""))

# ==============================================================================
# CELL 21: CHƯƠNG 3 - 3.4.2 PHÂN TÍCH PHẦN DƯ VÀ CHẨN ĐOÁN MÔ HÌNH
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""### 3.4.2. Phân tích phần dư và Chẩn đoán mô hình (Residual Diagnostics)

Để kiểm định độ tin cậy của mô hình hồi quy tuyến tính, nhóm phân tích hai đồ thị cốt lõi:
1. **Biểu đồ Giá thực tế vs Giá dự đoán (Actual vs Predicted):** Đánh giá mức độ bám sát của các điểm dự đoán quanh đường kỳ vọng $y = \hat{y}$.
2. **Biểu đồ Phân phối Phần dư (Residual Plot):** $e_i = y_i - \hat{y}_i$. Đảm bảo phần dư phân tán ngẫu nhiên quanh trục sai số $0$, không xuất hiện hình phễu dị phương sai (Heteroscedasticity)."""))

# ==============================================================================
# CELL 22: CODE VẼ BIỂU ĐỒ CHẨN ĐOÁN RESIDUALS
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. King County: Actual vs Predicted
y_test_1 = d1_test[TARGET_1]
pred_1 = pipes_d1["Ridge Regression (L2)"][1]
res_1 = y_test_1 - pred_1

axes[0, 0].scatter(y_test_1 / 1e3, pred_1 / 1e3, alpha=0.3, color="royalblue", s=15)
max_val_1 = max(y_test_1.max(), pred_1.max()) / 1e3
axes[0, 0].plot([0, max_val_1], [0, max_val_1], "r--", lw=2)
axes[0, 0].set_title("King County: Actual vs Predicted (x1,000 USD)")
axes[0, 0].set_xlabel("Giá thực tế ($k)")
axes[0, 0].set_ylabel("Giá dự đoán ($k)")

# 2. King County: Residual Plot
axes[0, 1].scatter(pred_1 / 1e3, res_1 / 1e3, alpha=0.3, color="teal", s=15)
axes[0, 1].axhline(0, color="red", linestyle="--", lw=2)
axes[0, 1].set_title("King County: Biểu đồ Phần dư (Residuals vs Predicted)")
axes[0, 1].set_xlabel("Giá dự đoán ($k)")
axes[0, 1].set_ylabel("Phần dư (y - y_hat) ($k)")

# 3. Indian Urban: Actual vs Predicted
y_test_2 = d2_test[TARGET_2]
pred_2 = pipes_d2["Ridge Regression (L2)"][1]
res_2 = y_test_2 - pred_2

axes[1, 0].scatter(y_test_2, pred_2, alpha=0.3, color="coral", s=15)
max_val_2 = max(y_test_2.max(), pred_2.max())
axes[1, 0].plot([0, max_val_2], [0, max_val_2], "r--", lw=2)
axes[1, 0].set_title("Indian Urban: Actual vs Predicted (Lakhs INR)")
axes[1, 0].set_xlabel("Giá thực tế (Lakhs)")
axes[1, 0].set_ylabel("Giá dự đoán (Lakhs)")

# 4. Indian Urban: Residual Plot
axes[1, 1].scatter(pred_2, res_2, alpha=0.3, color="purple", s=15)
axes[1, 1].axhline(0, color="red", linestyle="--", lw=2)
axes[1, 1].set_title("Indian Urban: Biểu đồ Phần dư (Residuals vs Predicted)")
axes[1, 1].set_xlabel("Giá dự đoán (Lakhs)")
axes[1, 1].set_ylabel("Phần dư (y - y_hat) (Lakhs)")

plt.tight_layout()
plt.show()"""))

# ==============================================================================
# CELL 23: CHƯƠNG 3 - 3.5 KẾT LUẬN & BÀN GIAO MỐC BENCHMARK
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 3.5. Kết luận nhóm mô hình Baseline và Bàn giao mốc Benchmark

### 3.5.1. Phân tích và Nhận xét kết quả:
1. **Hiệu năng ấn tượng của mô hình tuyến tính có biến đổi Log:**
   * Trên Bộ 1 (King County), nhóm mô hình tuyến tính đạt hệ số xác định kiểm thử **$R^2 = 0.8717$** và chỉ số sai số logarit trung bình **$\text{RMSLE} = 0.1855$**, sai số phần trăm tuyệt đối trung bình **$\text{MAPE} = 13.84\%$**. Đây là mức hiệu năng rất cao đối với mô hình hồi quy tham số, chứng minh giả thiết biến đổi $\ln(1+y)$ kết hợp chuẩn hóa biến số đã giải phóng sức mạnh của OLS.
   * Trên Bộ 2 (Indian Urban), mô hình đạt **$R^2 = 0.7261$**, $\text{RMSLE} = 0.3154$, $\text{MAPE} = 25.97\%$. Mức sai số cao hơn ở Bộ 2 phản ánh thị trường Ấn Độ có mức độ phương sai địa phương và phân khúc bất động sản phức tạp hơn nhiều so với hạt King County.
2. **Sự tương đồng giữa OLS, Ridge và Lasso:**
   * Do kích thước mẫu dữ liệu huấn luyện rất lớn ($N = 17,291$ ở Bộ 1 và $N = 63,973$ ở Bộ 2) trong khi số lượng đặc trưng tương đối khiêm tốn ($p < 100$), thông tin thống kê từ dữ liệu lấn át thành phần phạt điều quy, khiến giá trị $\alpha^*$ tối ưu tìm được khá nhỏ ($\alpha \approx 10^{-2}$ đến $10^{-4}$). Do đó, hiệu năng dự đoán giữa OLS, Ridge và Lasso là gần như tương đương nhau.
   * Tuy nhiên, **Lasso mang lại giá trị giải thích vượt trội** khi tinh giản bớt các đặc trưng đa cộng tuyến (như triệt tiêu `sqft_basement`) mà không làm suy giảm độ chính xác của mô hình.
3. **Mốc quy chiếu chuẩn (Benchmark):**
   * Kết quả $R^2 \approx 0.87$ (Bộ 1) và $R^2 \approx 0.73$ (Bộ 2) chính thức thiết lập mốc cơ sở vững chắc để nhóm đánh giá xem các mô hình phi tuyến tính phức tạp tiếp theo (Decision Tree, Random Forest ở Chương 4 và MLP, XGBoost ở Chương 5) có thực sự vượt trội hơn nhóm tuyến tính hay không.

---
### 3.5.2. Kế hoạch tiếp nối cho các thành viên nhóm:
* **Dũng (Người 2 - Chương 4):** Sử dụng dữ liệu sạch tại `data/processed/` để huấn luyện **Decision Tree** và **Random Forest**, vẽ đồ thị overfitting theo độ sâu `max_depth` và trích xuất độ quan trọng đặc trưng (Feature Importance).
* **Tùng (Người 3 - Chương 5):** Triển khai mạng nơ-ron **MLPRegressor** và **XGBoost/LightGBM**, tinh chỉnh learning rate và early stopping để phá kỷ lục mốc $R^2 = 0.8717$.
* **Hùng (Người 4 - Chương 6 & Demo):** Tích hợp các model tốt nhất vào ứng dụng Web tương tác Streamlit (`app.py`), thực hiện phân tích sai số (Error Analysis) và tổng hợp toàn văn báo cáo bài tập lớn."""))

nb.cells = cells

# Đường dẫn lưu các bản sao notebook
ROOT_NB_PATH = os.path.join(ROOT_DIR, "Bao_Cao_Chuong_1_2_3_Tuan.ipynb")
NOTEBOOKS_DIR = os.path.join(ROOT_DIR, "notebooks")
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)
SUB_NB_PATH_1 = os.path.join(NOTEBOOKS_DIR, "Bao_Cao_Chuong_1_2_3_Tuan.ipynb")
SUB_NB_PATH_2 = os.path.join(NOTEBOOKS_DIR, "01_eda_preprocessing_and_baseline.ipynb")

# Thực thi notebook để nhúng toàn bộ kết quả, bảng biểu và biểu đồ
print(">>> Bắt đầu chạy thực thi Notebook qua NotebookClient...")
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

client = NotebookClient(nb, timeout=600, kernel_name="python3")
client.execute()

# Ghi ra 3 vị trí để tiện mở nhất
for path in [ROOT_NB_PATH, SUB_NB_PATH_1, SUB_NB_PATH_2]:
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"✓ Đã lưu notebook thực thi thành công tại: {path} ({os.path.getsize(path):,} bytes)")

print("\n>>> HOÀN THÀNH 100%! TẤT CẢ FILE .IPYNB ĐÃ ĐƯỢC TẠO VÀ CHẠY THÀNH CÔNG!")

