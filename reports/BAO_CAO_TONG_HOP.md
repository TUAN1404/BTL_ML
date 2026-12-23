# BÁO CÁO ĐỒ ÁN MÔN HỌC: HỌC MÁY (PTIT)
## Đề tài: Dự đoán giá bất động sản (King County & Indian Urban Housing)

> **Trạng thái gộp:** Đầy đủ 4 phần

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
- [NỘI DUNG BÁO CÁO BÀI TẬP LỚN: CHƯƠNG 5](#nội-dung-báo-cáo-bài-tập-lớn-chương-5)
- [CHƯƠNG 5: NHÓM MÔ HÌNH NÂNG CAO (NEURAL NETWORK & GRADIENT BOOSTING) VÀ PIPELINE DÙNG CHUNG](#chương-5-nhóm-mô-hình-nâng-cao-neural-network-gradient-boosting-và-pipeline-dùng-chung)
  - [5.1 Kiến trúc Pipeline dùng chung và Quy trình Đánh giá Không rò rỉ dữ liệu](#51-kiến-trúc-pipeline-dùng-chung-và-quy-trình-đánh-giá-không-rò-rỉ-dữ-liệu)
    - [5.1.1 ColumnTransformer qua `build_preprocessor`](#511-columntransformer-qua-build-preprocessor)
    - [5.1.2 Biến đổi mục tiêu bằng `TransformedTargetRegressor`](#512-biến-đổi-mục-tiêu-bằng-transformedtargetregressor)
    - [5.1.3 Đánh giá 5-Fold Cross-Validation không rò rỉ](#513-đánh-giá-5-fold-cross-validation-không-rò-rỉ)
    - [5.1.4 Các chỉ số đánh giá](#514-các-chỉ-số-đánh-giá)
  - [5.2 Mạng nơ-ron đa tầng (MLPRegressor)](#52-mạng-nơ-ron-đa-tầng-mlpregressor)
    - [5.2.1 Cơ sở toán học](#521-cơ-sở-toán-học)
    - [5.2.2 Không gian tìm kiếm và cấu hình tốt nhất](#522-không-gian-tìm-kiếm-và-cấu-hình-tốt-nhất)
    - [5.2.3 Thời gian và sự hội tụ đo được](#523-thời-gian-và-sự-hội-tụ-đo-được)
    - [5.2.4 Kết quả và độ ổn định](#524-kết-quả-và-độ-ổn-định)
  - [5.3 Nhóm mô hình Gradient Boosting trên cây (XGBoost và LightGBM)](#53-nhóm-mô-hình-gradient-boosting-trên-cây-xgboost-và-lightgbm)
    - [5.3.1 Cơ sở toán học](#531-cơ-sở-toán-học)
    - [5.3.2 So sánh XGBoost và LightGBM](#532-so-sánh-xgboost-và-lightgbm)
    - [5.3.3 Tinh chỉnh siêu tham số và cấu hình tốt nhất](#533-tinh-chỉnh-siêu-tham-số-và-cấu-hình-tốt-nhất)
    - [5.3.4 Early stopping](#534-early-stopping)
    - [5.3.5 Độ quan trọng đặc trưng](#535-độ-quan-trọng-đặc-trưng)
  - [5.4 Khả năng tổng quát hóa, chẩn đoán phần dư và sai số theo phân khúc giá](#54-khả-năng-tổng-quát-hóa-chẩn-đoán-phần-dư-và-sai-số-theo-phân-khúc-giá)
    - [5.4.1 Train, CV và Test](#541-train-cv-và-test)
    - [5.4.2 Dự đoán so với thực tế và phần dư](#542-dự-đoán-so-với-thực-tế-và-phần-dư)
    - [5.4.3 Sai số theo phân khúc giá](#543-sai-số-theo-phân-khúc-giá)
  - [5.5 So sánh tổng hợp 9 mô hình và thảo luận trung thực](#55-so-sánh-tổng-hợp-9-mô-hình-và-thảo-luận-trung-thực)
    - [5.5.1 Bảng so sánh trên d1 (King County, USD)](#551-bảng-so-sánh-trên-d1-king-county-usd)
    - [5.5.2 Bảng so sánh trên d2 (Indian Urban, Lakhs)](#552-bảng-so-sánh-trên-d2-indian-urban-lakhs)
    - [5.5.3 Nhận xét trung thực](#553-nhận-xét-trung-thực)
    - [5.5.4 Hạn chế về việc chọn mô hình](#554-hạn-chế-về-việc-chọn-mô-hình)
    - [5.5.5 Bàn giao checkpoint cho thành viên phụ trách ứng dụng](#555-bàn-giao-checkpoint-cho-thành-viên-phụ-trách-ứng-dụng)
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
15. Đường cong loss MLP trên d1
16. Đường cong loss MLP trên d2
17. Độ quan trọng đặc trưng XGBoost trên d1
18. Độ quan trọng đặc trưng LightGBM trên d1
19. Độ quan trọng đặc trưng XGBoost trên d2
20. Độ quan trọng đặc trưng LightGBM trên d2
21. Phương sai CV trên d1
22. Phương sai CV trên d2
23. Dự đoán so với thực tế của mô hình tốt nhất trên d1
24. Phần dư của mô hình tốt nhất trên d1
25. Dự đoán so với thực tế của mô hình tốt nhất trên d2
26. Phần dư của mô hình tốt nhất trên d2
27. So sánh R2 của 9 mô hình
28. So sánh RMSLE của 9 mô hình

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

---

# CHƯƠNG 6: ĐÁNH GIÁ TỔNG HỢP, PHÂN TÍCH SAI SỐ VÀ TRIỂN KHAI ỨNG DỤNG WEB DEMO

> **Trạng thái tài liệu:** Bản dựng khung (`T-06`, Phase 4A). Mục **6.3** đã hoàn thiện theo mã nguồn `app.py` thực tế. Các mục **6.1**, **6.2**, **6.4** đang giữ `[Placeholder]` cho các số liệu thực nghiệm cuối cùng sau khi tích hợp `common/models/neural_boost.py` (`T-03`) và hoàn tất kiểm thử End-to-End (`T-08`). Tuyệt đối không suy diễn hoặc tự điền số liệu chưa đo.

---

## 6.1. Tổng hợp và đối sánh hiệu năng các nhóm mô hình

### 6.1.1. Bảng tổng hợp kết quả thực nghiệm trên tập Test

Nguồn dữ liệu duy nhất: `results/summary_comparison.csv` (xuất từ `main.py --save-best-models`).

#### Bộ 1: King County House Sales (`King County (USD) (Test)`)

<!-- AUTO:COMP_D1_START -->
| Model | R² | RMSE (USD) | RMSLE | MAE (USD) | MAPE (%) | Training Time (s) | CV R² (mean) | CV RMSLE (mean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression (OLS) | 0.8717 | 133,412.02 | 0.1855 | 74,431.08 | 13.84 | 0.13 | 0.7828 | 0.1834 |
| Ridge Regression (L2) | 0.8717 | 133,409.32 | 0.1855 | 74,431.32 | 13.84 | 2.75 | 0.7828 | 0.1834 |
| Lasso Regression (L1) | 0.8716 | 133,478.56 | 0.1862 | 74,716.70 | 13.92 | 57.02 | 0.7853 | 0.1840 |
| Decision Tree (Unconstrained) | 0.7745 | 176,888.23 | 0.2497 | 99,620.94 | 18.21 | 0.32 | 0.7447 | 0.2538 |
| Decision Tree (Tuned) | 0.7871 | 171,865.86 | 0.2206 | 91,987.50 | 16.27 | 0.22 | 0.7869 | 0.2146 |
| Random Forest (Tuned) | 0.8765 | 130,900.70 | 0.1778 | 69,924.12 | 12.61 | 15.53 | 0.8616 | 0.1744 |
| MLPRegressor (Tuned) | 0.8835 | 127,148.67 | 0.1806 | 71,851.96 | 13.39 | 14.20 | 0.7667 | 0.1881 |
| XGBoost (Tuned) | 0.9133 | 109,711.51 | 0.1599 | 60,995.00 | 11.44 | 2.72 | 0.8964 | 0.1584 |
| LightGBM (Tuned) | 0.9103 | 111,567.41 | 0.1605 | 61,398.70 | 11.52 | 1.38 | 0.8983 | 0.1586 |
<!-- AUTO:COMP_D1_END --> —   | —          | —     | —         | —        | —                 | —            | —               |

#### Bộ 2: Indian Urban Housing (`Indian Urban (Lakhs) (Test)`)

<!-- AUTO:COMP_D2_START -->
| Model | R² | RMSE (Lakhs) | RMSLE | MAE (Lakhs) | MAPE (%) | Training Time (s) | CV R² (mean) | CV RMSLE (mean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression (OLS) | 0.7261 | 78.65 | 0.3154 | 35.54 | 25.97 | 0.32 | 0.7551 | 0.3148 |
| Ridge Regression (L2) | 0.7261 | 78.65 | 0.3154 | 35.54 | 25.97 | 4.70 | 0.7551 | 0.3148 |
| Lasso Regression (L1) | 0.7263 | 78.62 | 0.3154 | 35.54 | 25.97 | 2.09 | 0.7553 | 0.3148 |
| Decision Tree (Unconstrained) | 0.5532 | 100.45 | 0.4302 | 48.00 | 36.44 | 0.89 | 0.5323 | 0.4318 |
| Decision Tree (Tuned) | 0.7386 | 76.83 | 0.3188 | 35.33 | 26.02 | 0.62 | 0.7686 | 0.3198 |
| Random Forest (Tuned) | 0.7563 | 74.18 | 0.2984 | 33.17 | 24.29 | 10.45 | 0.7867 | 0.2974 |
| MLPRegressor (Tuned) | 0.7635 | 73.08 | 0.2933 | 32.66 | 23.74 | 26.37 | 0.7911 | 0.2932 |
| XGBoost (Tuned) | 0.7626 | 73.22 | 0.2928 | 32.62 | 23.80 | 7.82 | 0.7942 | 0.2912 |
| LightGBM (Tuned) | 0.7619 | 73.33 | 0.2927 | 32.60 | 23.79 | 2.56 | 0.7939 | 0.2913 |
<!-- AUTO:COMP_D2_END --> —   | —            | —     | —           | —        | —                 | —            | —               |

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

<!-- AUTO:TOP5_D1_START -->
**Top 5 theo `Abs_Error` giảm dần (`results/d1_top5_errors.csv`):**

| test_row_index | bedrooms | bathrooms | sqft_living | grade | y_true | y_pred | Residual | Abs_Error | Pct_Error (%) | Log_Error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4214 | 5.0 | 6.0 | 7120.0 | 12.0 | 900,000.00 | 2,718,613.25 | -1,818,613.25 | 1,818,613.25 | 202.07 | 1.1055 |
| 146 | 3.0 | 2.5 | 3930.0 | 8.0 | 3,070,000.00 | 1,627,509.00 | 1,442,491.00 | 1,442,491.00 | 46.99 | 0.6346 |
| 3345 | 4.0 | 3.75 | 4475.0 | 12.0 | 2,574,000.00 | 3,806,546.25 | -1,232,546.25 | 1,232,546.25 | 47.88 | 0.3913 |
| 2824 | 3.0 | 2.25 | 3230.0 | 9.0 | 2,110,000.00 | 1,060,018.00 | 1,049,982.00 | 1,049,982.00 | 49.76 | 0.6884 |
| 1303 | 6.0 | 4.75 | 5480.0 | 11.0 | 3,650,000.00 | 4,489,830.00 | -839,830.00 | 839,830.00 | 23.01 | 0.2071 |

**Top 5 theo `Pct_Error (%)` giảm dần (trong nhóm Top 5 `Abs_Error`):**

| test_row_index | bedrooms | bathrooms | sqft_living | grade | y_true | y_pred | Residual | Abs_Error | Pct_Error (%) | Log_Error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4214 | 5.0 | 6.0 | 7120.0 | 12.0 | 900,000.00 | 2,718,613.25 | -1,818,613.25 | 1,818,613.25 | 202.07 | 1.1055 |
| 2824 | 3.0 | 2.25 | 3230.0 | 9.0 | 2,110,000.00 | 1,060,018.00 | 1,049,982.00 | 1,049,982.00 | 49.76 | 0.6884 |
| 3345 | 4.0 | 3.75 | 4475.0 | 12.0 | 2,574,000.00 | 3,806,546.25 | -1,232,546.25 | 1,232,546.25 | 47.88 | 0.3913 |
| 146 | 3.0 | 2.5 | 3930.0 | 8.0 | 3,070,000.00 | 1,627,509.00 | 1,442,491.00 | 1,442,491.00 | 46.99 | 0.6346 |
| 1303 | 6.0 | 4.75 | 5480.0 | 11.0 | 3,650,000.00 | 4,489,830.00 | -839,830.00 | 839,830.00 | 23.01 | 0.2071 |
<!-- AUTO:TOP5_D1_END -->
<!-- AUTO:TOP5_D2_START -->
**Top 5 theo `Abs_Error` giảm dần (`results/d2_top5_errors.csv`):**

| test_row_index | City | Property_Type | BHK | Super_Area_SqFt | y_true | y_pred | Residual | Abs_Error | Pct_Error (%) | Log_Error |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8030 | Mumbai | Builder Floor | 1 | 3277.7 | 3,334.92 | 845.98 | 2,488.94 | 2,488.94 | 74.63 | 1.3708 |
| 10412 | Mumbai | Villa | 2 | 2821.13 | 3,216.46 | 972.60 | 2,243.86 | 2,243.86 | 69.76 | 1.1953 |
| 14596 | Delhi | Villa | 2 | 2533.38 | 2,066.85 | 512.73 | 1,554.12 | 1,554.12 | 75.19 | 1.3926 |
| 10267 | Mumbai | Apartment | 2 | 2032.83 | 2,147.29 | 606.28 | 1,541.01 | 1,541.01 | 71.77 | 1.2634 |
| 854 | Delhi | Apartment | 3 | 1685.26 | 1,950.03 | 424.46 | 1,525.58 | 1,525.58 | 78.23 | 1.5230 |

**Top 5 theo `Pct_Error (%)` giảm dần (trong nhóm Top 5 `Abs_Error`):**

| test_row_index | City | Property_Type | BHK | Super_Area_SqFt | y_true | y_pred | Residual | Abs_Error | Pct_Error (%) | Log_Error |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 854 | Delhi | Apartment | 3 | 1685.26 | 1,950.03 | 424.46 | 1,525.58 | 1,525.58 | 78.23 | 1.5230 |
| 14596 | Delhi | Villa | 2 | 2533.38 | 2,066.85 | 512.73 | 1,554.12 | 1,554.12 | 75.19 | 1.3926 |
| 8030 | Mumbai | Builder Floor | 1 | 3277.7 | 3,334.92 | 845.98 | 2,488.94 | 2,488.94 | 74.63 | 1.3708 |
| 10267 | Mumbai | Apartment | 2 | 2032.83 | 2,147.29 | 606.28 | 1,541.01 | 1,541.01 | 71.77 | 1.2634 |
| 10412 | Mumbai | Villa | 2 | 2821.13 | 3,216.46 | 972.60 | 2,243.86 | 2,243.86 | 69.76 | 1.1953 |
<!-- AUTO:TOP5_D2_END -->

### 6.2.2. Thống kê sai số theo 4 phân khúc giá (Quartiles Q1–Q4)

<!-- AUTO:SEG_START -->
**King County (`d1_segment_errors.csv`)**

| Segment | count | y_true_min | y_true_max | MAE | RMSE | MAPE (%) | RMSLE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Thấp (Q1) | 1094 | 78,000.00 | 320,000.00 | 34,156.25 | 50,245.93 | 15.16 | 0.1975 |
| Trung bình (Q2) | 1088 | 320,600.00 | 450,000.00 | 38,247.69 | 57,388.36 | 9.96 | 0.1380 |
| Cao (Q3) | 1088 | 452,000.00 | 650,000.00 | 49,589.45 | 69,032.36 | 9.12 | 0.1332 |
| Siêu sang (Q4) | 1051 | 651,000.00 | 5,110,800.00 | 124,287.03 | 196,254.59 | 11.48 | 0.1627 |

**Indian Urban (`d2_segment_errors.csv`)**

| Segment | count | y_true_min | y_true_max | MAE | RMSE | MAPE (%) | RMSLE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Thấp (Q1) | 3999 | 5.32 | 53.90 | 9.89 | 13.19 | 29.15 | 0.2980 |
| Trung bình (Q2) | 3998 | 53.91 | 95.98 | 17.37 | 23.01 | 23.77 | 0.2736 |
| Cao (Q3) | 3998 | 95.99 | 175.67 | 27.38 | 35.82 | 20.95 | 0.2620 |
| Siêu sang (Q4) | 3999 | 175.73 | 3,334.92 | 75.77 | 139.71 | 21.27 | 0.3322 |
<!-- AUTO:SEG_END -->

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
