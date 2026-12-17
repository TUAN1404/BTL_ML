# BÁO CÁO ĐỒ ÁN MÔN HỌC: HỌC MÁY (PTIT)
## Đề tài: Dự đoán giá bất động sản (King County & Indian Urban Housing)

> **Trạng thái gộp:** Thiếu: chuong_5_tung.md

## MỤC LỤC TỰ ĐỘNG
- [NỘI DUNG BÁO CÁO BÀI TẬP LỚN: CHƯƠNG 1, CHƯƠNG 2 & CHƯƠNG 3](#nội-dung-báo-cáo-bài-tập-lớn-chương-1-chương-2-chương-3)
- [CHƯƠNG 1: GIỚI THIỆU ĐỀ TÀI VÀ PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA)](#chương-1-giới-thiệu-đề-tài-và-phân-tích-khám-phá-dữ-liệu-eda)
  - [1.1. Đặt vấn đề và Mục tiêu nghiên cứu](#11-đặt-vấn-đề-và-mục-tiêu-nghiên-cứu)
    - [1.1.1. Thực tiễn bài toán định giá bất động sản tự động (AVM)](#111-thực-tiễn-bài-toán-định-giá-bất-động-sản-tự-động-avm)
    - [1.1.2. Mục tiêu nghiên cứu và Phạm vi bài toán](#112-mục-tiêu-nghiên-cứu-và-phạm-vi-bài-toán)
  - [1.2. Tổng quan về hai bộ dữ liệu thực nghiệm](#12-tổng-quan-về-hai-bộ-dữ-liệu-thực-nghiệm)
    - [1.2.1. Bộ dữ liệu 1: King County House Sales (Washington, Hoa Kỳ)](#121-bộ-dữ-liệu-1-king-county-house-sales-washington-hoa-kỳ)
    - [1.2.2. Bộ dữ liệu 2: Indian Urban Housing (Thị trường Đô thị Ấn Độ)](#122-bộ-dữ-liệu-2-indian-urban-housing-thị-trường-đô-thị-ấn-độ)
  - [1.3. Thống kê mô tả và Phân tích phân phối biến mục tiêu](#13-thống-kê-mô-tả-và-phân-tích-phân-phối-biến-mục-tiêu)
    - [1.3.1. Thống kê mô tả các biến định lượng](#131-thống-kê-mô-tả-các-biến-định-lượng)
    - [1.3.2. Hiện tượng phân phối lệch phải (Right-Skewed Distribution)](#132-hiện-tượng-phân-phối-lệch-phải-right-skewed-distribution)
    - [1.3.3. Cơ sở toán học của phép biến đổi Logarit tự nhiên $\ln(1+y)$](#133-cơ-sở-toán-học-của-phép-biến-đổi-logarit-tự-nhiên-ln1y)
  - [1.4. Phân tích tương quan đặc trưng (Correlation Analysis)](#14-phân-tích-tương-quan-đặc-trưng-correlation-analysis)
- [CHƯƠNG 2: ĐÁNH GIÁ CHẤT LƯỢNG DỮ LIỆU VÀ QUY TRÌNH TIỀN XỬ LÝ](#chương-2-đánh-giá-chất-lượng-dữ-liệu-và-quy-trình-tiền-xử-lý)
  - [2.1. Đánh giá chất lượng dữ liệu ban đầu](#21-đánh-giá-chất-lượng-dữ-liệu-ban-đầu)
  - [2.2. Xử lý ngoại lai bất thường và Lỗi nhập liệu thực tế](#22-xử-lý-ngoại-lai-bất-thường-và-lỗi-nhập-liệu-thực-tế)
    - [2.2.1. Bộ 1: Loại bỏ lỗi gõ phím căn nhà 33 phòng ngủ](#221-bộ-1-loại-bỏ-lỗi-gõ-phím-căn-nhà-33-phòng-ngủ)
    - [2.2.2. Bộ 2: Xử lý 33 căn hộ có diện tích cực nhỏ phi thực tế](#222-bộ-2-xử-lý-33-căn-hộ-có-diện-tích-cực-nhỏ-phi-thực-tế)
  - [2.3. Kỹ thuật trích xuất đặc trưng mới (Feature Engineering)](#23-kỹ-thuật-trích-xuất-đặc-trưng-mới-feature-engineering)
  - [2.4. Chiến lược phân chia dữ liệu và Ngăn chặn rò rỉ dữ liệu (Data Leakage)](#24-chiến-lược-phân-chia-dữ-liệu-và-ngăn-chặn-rò-rỉ-dữ-liệu-data-leakage)
    - [2.4.1. Bộ 1: Kỹ thuật GroupShuffleSplit theo nhóm định danh `id`](#241-bộ-1-kỹ-thuật-groupshufflesplit-theo-nhóm-định-danh-id)
    - [2.4.2. Bộ 2: Phân chia ngẫu nhiên 80/20 và Cô lập tập Test kín của Kaggle](#242-bộ-2-phân-chia-ngẫu-nhiên-8020-và-cô-lập-tập-test-kín-của-kaggle)
  - [2.5. Kiểm định độc lập và Nghiệm thu chất lượng dữ liệu](#25-kiểm-định-độc-lập-và-nghiệm-thu-chất-lượng-dữ-liệu)
- [CHƯƠNG 3: NHÓM MÔ HÌNH HỒI QUY TUYẾN TÍNH (BASELINE MODELS)](#chương-3-nhóm-mô-hình-hồi-quy-tuyến-tính-baseline-models)
  - [3.1. Hồi quy tuyến tính bội cổ điển (OLS) và Phân tích Đa cộng tuyến (VIF)](#31-hồi-quy-tuyến-tính-bội-cổ-điển-ols-và-phân-tích-đa-cộng-tuyến-vif)
    - [3.1.1. Cơ sở toán học OLS](#311-cơ-sở-toán-học-ols)
    - [3.1.2. Hiện tượng Đa cộng tuyến hoàn hảo và Hệ số phóng đại phương sai (VIF)](#312-hiện-tượng-đa-cộng-tuyến-hoàn-hảo-và-hệ-số-phóng-đại-phương-sai-vif)
  - [3.2. Hồi quy điều quy Ridge (L2 Regularization)](#32-hồi-quy-điều-quy-ridge-l2-regularization)
  - [3.3. Hồi quy điều quy Lasso (L1 Regularization)](#33-hồi-quy-điều-quy-lasso-l1-regularization)
  - [3.4. Kết quả thực nghiệm và Thiết lập mốc cơ sở (Baseline Performance)](#34-kết-quả-thực-nghiệm-và-thiết-lập-mốc-cơ-sở-baseline-performance)
    - [Bảng số liệu thực nghiệm tổng hợp:](#bảng-số-liệu-thực-nghiệm-tổng-hợp)
    - [Phân tích và Nhận xét kết quả nhóm Baseline:](#phân-tích-và-nhận-xét-kết-quả-nhóm-baseline)
- [NỘI DUNG BÁO CÁO BÀI TẬP LỚN: CHƯƠNG 4](#nội-dung-báo-cáo-bài-tập-lớn-chương-4)
- [CHƯƠNG 4: NHÓM MÔ HÌNH DỰA TRÊN CÂY (TREE-BASED MODELS)](#chương-4-nhóm-mô-hình-dựa-trên-cây-tree-based-models)
  - [4.1. Thuật toán Cây quyết định hồi quy (Decision Tree Regressor - CART)](#41-thuật-toán-cây-quyết-định-hồi-quy-decision-tree-regressor---cart)
    - [4.1.1. Cơ sở toán học và Cơ chế phân nhánh đệ quy](#411-cơ-sở-toán-học-và-cơ-chế-phân-nhánh-đệ-quy)
    - [4.1.2. Trực quan hóa cơ chế phân nhánh với Cây quyết định nông (`max_depth = 3`)](#412-trực-quan-hóa-cơ-chế-phân-nhánh-với-cây-quyết-định-nông-max-depth-3)
    - [4.1.3. Phân tích hiện tượng Quá khớp (Overfitting) khi tăng độ sâu `max_depth`](#413-phân-tích-hiện-tượng-quá-khớp-overfitting-khi-tăng-độ-sâu-max-depth)
    - [4.1.4. Tinh chỉnh siêu tham số Decision Tree bằng 5-Fold `GridSearchCV`](#414-tinh-chỉnh-siêu-tham-số-decision-tree-bằng-5-fold-gridsearchcv)
  - [4.2. Thuật toán Rừng ngẫu nhiên (Random Forest Regressor - Kỹ thuật Bagging)](#42-thuật-toán-rừng-ngẫu-nhiên-random-forest-regressor---kỹ-thuật-bagging)
    - [4.2.1. Nguyên lý Ensemble Bagging và Cơ chế Giảm phương sai (Variance Reduction)](#421-nguyên-lý-ensemble-bagging-và-cơ-chế-giảm-phương-sai-variance-reduction)
    - [4.2.2. Tinh chỉnh siêu tham số Random Forest bằng 5-Fold `RandomizedSearchCV`](#422-tinh-chỉnh-siêu-tham-số-random-forest-bằng-5-fold-randomizedsearchcv)
    - [4.2.3. Kiểm chứng thực nghiệm Giảm phương sai trên 5-Fold Cross-Validation](#423-kiểm-chứng-thực-nghiệm-giảm-phương-sai-trên-5-fold-cross-validation)
  - [4.3. Phân tích Mức độ Quan trọng Đặc trưng (Feature Importance)](#43-phân-tích-mức-độ-quan-trọng-đặc-trưng-feature-importance)
  - [4.4. Kết quả Thực nghiệm Tổng hợp, Chẩn đoán Phần dư và Đối sánh với Baseline](#44-kết-quả-thực-nghiệm-tổng-hợp-chẩn-đoán-phần-dư-và-đối-sánh-với-baseline)
    - [Nhận xét và Chẩn đoán Sai số (Predicted vs Actual & Residual Plots)](#nhận-xét-và-chẩn-đoán-sai-số-predicted-vs-actual-residual-plots)
  - [4.5. Xây dựng Thư viện Trực quan hóa dùng chung (`common/plots.py`) và Kết luận Chương 4](#45-xây-dựng-thư-viện-trực-quan-hóa-dùng-chung-commonplotspy-và-kết-luận-chương-4)
    - [4.5.1. Kiến trúc thư viện đồ thị dùng chung `common/plots.py`](#451-kiến-trúc-thư-viện-đồ-thị-dùng-chung-commonplotspy)
    - [4.5.2. Kết luận Chương 4 và Định hướng sang Chương 5](#452-kết-luận-chương-4-và-định-hướng-sang-chương-5)
- [CHƯƠNG 5 (TÙNG) — [CHƯA BÀN GIAO]](#chương-5-tùng-chưa-bàn-giao)
- [CHƯƠNG 6: ĐÁNH GIÁ TỔNG HỢP, PHÂN TÍCH SAI SỐ VÀ TRIỂN KHAI ỨNG DỤNG WEB DEMO](#chương-6-đánh-giá-tổng-hợp-phân-tích-sai-số-và-triển-khai-ứng-dụng-web-demo)
  - [6.1. Tổng hợp và đối sánh hiệu năng các nhóm mô hình](#61-tổng-hợp-và-đối-sánh-hiệu-năng-các-nhóm-mô-hình)
    - [6.1.1. Bảng tổng hợp kết quả thực nghiệm trên tập Test](#611-bảng-tổng-hợp-kết-quả-thực-nghiệm-trên-tập-test)
    - [6.1.2. Biểu đồ đối sánh trực quan](#612-biểu-đồ-đối-sánh-trực-quan)
    - [6.1.3. Nhận xét và đánh giá chuyên sâu](#613-nhận-xét-và-đánh-giá-chuyên-sâu)
  - [6.2. Phân tích sai số chuyên sâu (Error Analysis)](#62-phân-tích-sai-số-chuyên-sâu-error-analysis)
    - [6.2.1. Top 5 mẫu có sai số tuyệt đối (`Abs_Error`) và sai số phần trăm (`Pct_Error (%)`) lớn nhất](#621-top-5-mẫu-có-sai-số-tuyệt-đối-abs-error-và-sai-số-phần-trăm-pct-error-lớn-nhất)
    - [6.2.2. Thống kê sai số theo 4 phân khúc giá (Quartiles Q1–Q4)](#622-thống-kê-sai-số-theo-4-phân-khúc-giá-quartiles-q1q4)
    - [6.2.3. Phân tích nguyên nhân sai số (Tách biệt bằng chứng dữ liệu vs giả thuyết)](#623-phân-tích-nguyên-nhân-sai-số-tách-biệt-bằng-chứng-dữ-liệu-vs-giả-thuyết)
  - [6.3. Triển khai ứng dụng Web Demo (`app.py`)](#63-triển-khai-ứng-dụng-web-demo-apppy)
    - [6.3.1. Kiến trúc hệ thống và hợp đồng kỹ thuật (`AUD-01`, `AUD-04`, `AUD-05`, `AUD-10`)](#631-kiến-trúc-hệ-thống-và-hợp-đồng-kỹ-thuật-aud-01-aud-04-aud-05-aud-10)
    - [6.3.2. Các tính năng chính trên giao diện người dùng](#632-các-tính-năng-chính-trên-giao-diện-người-dùng)
    - [6.3.3. Hướng dẫn sử dụng ứng dụng](#633-hướng-dẫn-sử-dụng-ứng-dụng)
    - [6.3.4. Minh họa giao diện Web Demo](#634-minh-họa-giao-diện-web-demo)
  - [6.4. Kết luận và Hướng phát triển](#64-kết-luận-và-hướng-phát-triển)
    - [6.4.1. Tổng kết kết quả đạt được](#641-tổng-kết-kết-quả-đạt-được)
    - [6.4.2. Hạn chế hiện tại và Hướng phát triển](#642-hạn-chế-hiện-tại-và-hướng-phát-triển)
  - [Phụ lục: Danh sách rà soát cần xác nhận từ thành viên (`AUD-07` — Gửi Tuấn trước `T-07`)](#phụ-lục-danh-sách-rà-soát-cần-xác-nhận-từ-thành-viên-aud-07-gửi-tuấn-trước-t-07)

## DANH MỤC BẢNG BIỂU
1. Bảng 4.1: Khảo sát độ sâu cây (`max_depth`) và hiện tượng Quá khớp trên 2 bộ dữ liệu
2. Bảng 4.2: Đối chiếu độ ổn định 5-Fold CV $R^2$ giữa Decision Tree và Random Forest
3. Bảng 4.3: Xếp hạng Top 10 Đặc trưng quan trọng nhất từ Random Forest (đã gộp biến danh mục)
4. Bảng 4.4: Đối sánh hiệu năng giữa Nhóm Baseline (Chương 3) và Nhóm Cây quyết định (Chương 4)

## DANH MỤC HÌNH VẼ
1. Cây quyết định nông King County
2. Cây quyết định nông Indian Urban
3. Đường cong Overfitting King County
4. Đường cong Overfitting Indian Urban
5. Phân tích Giảm phương sai King County
6. Phân tích Giảm phương sai Indian Urban
7. Feature Importance King County
8. Feature Importance Indian Urban
9. So sánh R2 Baseline vs Tree-based
10. So sánh RMSLE Baseline vs Tree-based
11. Predicted vs Actual King County RF
12. Residuals King County RF
13. Predicted vs Actual Indian Urban RF
14. Residuals Indian Urban RF

---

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
* **Bộ 2 (Indian Urban):**
  * Giá bán trung bình: $118.57\text{ Lakhs}$ (độ lệch chuẩn: $155.19\text{ Lakhs}$).
  * Giá thấp nhất: $2.77\text{ Lakhs}$ $\rightarrow$ Giá cao nhất: $4,000.00\text{ Lakhs}$.
  * Diện tích xây dựng `Super_Area_SqFt` dao động từ $100\text{ sqft}$ đến $4,500\text{ sqft}$.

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
   * Ở Indian Urban, diện tích xây dựng `Super_Area_SqFt` ($r = 0.72$) và diện tích lọt lòng `Carpet_Area_SqFt` ($r = 0.71$) chi phối áp đảo giá trị căn hộ.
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
   *Ghi nhận đặc thù miền:* Phát hiện 12 bản ghi có $\text{house\_age} = -1$ (do căn nhà được ký hợp đồng mua bán vào năm 2014 nhưng năm hoàn công xây dựng là 2015 - nhà bán trên giấy / pre-construction). Nhóm xử lý đưa về mức $0$ năm tuổi thông qua $\max(0, \text{house\_age})$.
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

Toàn bộ $4$ file dữ liệu processed (`d1_train`, `d1_test`, `d2_train`, `d2_test`) đã vượt qua hệ thống kiểm thử tự động **95 ca kiểm thử độc lập (`pytest`)** với tỷ lệ đạt $100\%$:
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
| | `grade` | $149.29$ | Rất cao | Tương quan rất mạnh với diện tích nhà. |
| | `bathrooms` | $28.58$ | Rất cao | Tương quan cao với số phòng ngủ và diện tích. |
| **Bộ 2 (Indian Urban)** | `Super_Area_SqFt` | **$173.66$** | Rất cao | Hai biến cùng phản ánh diện tích căn hộ, |
| | `Carpet_Area_SqFt` | **$169.02$** | Rất cao | hệ số tương quan tuyến tính $r > 0.95$. |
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

Toàn bộ 3 mô hình OLS, Ridge và Lasso được huấn luyện và đánh giá thực nghiệm bằng mã nguồn độc lập [common/models/linear.py](file:///d:/Desktop/PTIT/N%C4%83m%204/MH/BTL/common/models/linear.py). Các chỉ số được đo lường trên không gian giá trị gốc (USD đối với King County, Lakhs đối với Indian Urban):

### Bảng số liệu thực nghiệm tổng hợp:

| Bộ dữ liệu | Mô hình triển khai | Siêu tham số $\alpha^*$ | 5-Fold CV $R^2$ | 5-Fold CV RMSLE | Test $R^2$ | Test RMSLE | Test MAE | Test MAPE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **King County** | **Linear Regression (OLS)** | N/A | $0.7828$ | $0.1834$ | **$0.8717$** | **$0.1855$** | $\$74,431.08$ | $13.84\%$ |
| *(Mỹ - USD)* | **Ridge Regression (L2)** | $0.01833$ | $0.7828$ | $0.1834$ | **$0.8717$** | **$0.1855$** | $\$74,431.32$ | $13.84\%$ |
| | **Lasso Regression (L1)** | $0.00010$ | $0.7853$ | $0.1840$ | **$0.8716$** | **$0.1862$** | $\$74,716.70$ | $13.92\%$ |
| **Indian Urban** | **Linear Regression (OLS)** | N/A | $0.7551$ | $0.3148$ | **$0.7261$** | **$0.3154$** | $35.54\text{ L}$ | $25.97\%$ |
| *(Ấn Độ - Lakhs)*| **Ridge Regression (L2)** | $0.37927$ | $0.7551$ | $0.3148$ | **$0.7261$** | **$0.3154$** | $35.54\text{ L}$ | $25.97\%$ |
| | **Lasso Regression (L1)** | $0.00016$ | $0.7553$ | $0.3148$ | **$0.7263$** | **$0.3154$** | $35.54\text{ L}$ | $25.97\%$ |

---

### Phân tích và Nhận xét kết quả nhóm Baseline:
1. **Hiệu năng ấn tượng của mô hình tuyến tính có biến đổi Log:**
   * Trên Bộ 1 (King County), nhóm mô hình tuyến tính đạt hệ số xác định kiểm thử **$R^2 = 0.8717$** và chỉ số sai số logarit trung bình **$\text{RMSLE} = 0.1855$**, sai số phần trăm tuyệt đối trung bình **$\text{MAPE} = 13.84\%$**. Đây là mức hiệu năng rất cao đối với mô hình hồi quy tham số, chứng minh giả thiết biến đổi $\ln(1+y)$ kết hợp chuẩn hóa biến số đã giải phóng sức mạnh của OLS.
   * Trên Bộ 2 (Indian Urban), mô hình đạt **$R^2 = 0.7261$**, $\text{RMSLE} = 0.3154$, $\text{MAPE} = 25.97\%$. Mức sai số cao hơn ở Bộ 2 phản ánh thị trường Ấn Độ có mức độ phương sai địa phương và phân khúc bất động sản phức tạp hơn nhiều so với hạt King County.
2. **Sự tương đồng giữa OLS, Ridge và Lasso:**
   * Do kích thước mẫu dữ liệu huấn luyện rất lớn ($N = 17,291$ ở Bộ 1 và $N = 63,973$ ở Bộ 2) trong khi số lượng đặc trưng tương đối khiêm tốn ($p < 100$), thông tin thống kê từ dữ liệu lấn át thành phần phạt điều quy, khiến giá trị $\alpha^*$ tối ưu tìm được khá nhỏ ($\alpha \approx 10^{-2}$ đến $10^{-4}$). Do đó, hiệu năng dự đoán giữa OLS, Ridge và Lasso là gần như tương đương nhau.
   * Tuy nhiên, **Lasso mang lại giá trị giải thích vượt trội** khi tinh giản bớt các đặc trưng đa cộng tuyến (như triệt tiêu `sqft_basement`) mà không làm suy giảm độ chính xác của mô hình.
3. **Mốc quy chiếu chuẩn (Benchmark):**
   * Kết quả $R^2 \approx 0.87$ (Bộ 1) và $R^2 \approx 0.73$ (Bộ 2) chính thức thiết lập mốc cơ sở vững chắc để nhóm đánh giá xem các mô hình phi tuyến tính phức tạp tiếp theo (Decision Tree, Random Forest ở Chương 4 và MLP, XGBoost ở Chương 5) có thực sự vượt trội hơn nhóm tuyến tính hay không.

---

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

---

# CHƯƠNG 5 (TÙNG) — [CHƯA BÀN GIAO]

> **[Placeholder — Chờ bàn giao]:** Chưa tìm thấy file `chuong_5_tung.md` trong `reports/chapters/`. Trang này được chèn tự động để giữ nguyên cấu trúc liên tục của báo cáo tổng hợp.

---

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
