"""Mô-đun định nghĩa các chỉ số đánh giá (Evaluation Metrics) chuẩn cho bài toán hồi quy.
File: common/metrics.py

Bao gồm:
- R2 (Hệ số xác định - R-squared)
- RMSE (Căn bậc hai sai số bình phương trung bình - Root Mean Squared Error)
- RMSLE (Căn bậc hai sai số logarit trung bình - Root Mean Squared Log Error)
- MAE (Sai số tuyệt đối trung bình - Mean Absolute Error)
- MAPE (Tỉ lệ phần trăm sai số tuyệt đối trung bình - Mean Absolute Percentage Error)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_percentage_error,
)


def calculate_metrics(y_true, y_pred, model_name="Model", dataset_name="Dataset"):
    """Tính toán toàn bộ 5 chỉ số đánh giá cốt lõi trên thang đo giá trị gốc (USD hoặc Lakhs).

    Tham số:
        y_true (array-like): Nhãn thực tế (chưa log).
        y_pred (array-like): Giá trị dự đoán (đã giải phóng log qua expm1, chưa scale).
        model_name (str): Tên mô hình.
        dataset_name (str): Tên tập dữ liệu hoặc tập đánh giá (Train/CV/Test).

    Trả về:
        dict: Chứa các chỉ số r2, rmse, rmsle, mae, mape.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    # Đảm bảo không có giá trị âm trước khi tính logarit (phòng ngừa sai số làm tròn số học)
    y_pred_clipped = np.clip(y_pred, a_min=0.0, a_max=None)
    y_true_clipped = np.clip(y_true, a_min=0.0, a_max=None)

    # 1. R2 Score
    r2 = float(r2_score(y_true, y_pred))

    # 2. MAE
    mae = float(mean_absolute_error(y_true, y_pred))

    # 3. RMSE
    rmse = float(root_mean_squared_error(y_true, y_pred))

    # 4. RMSLE: căn bậc hai của MSE trên không gian log1p
    log_true = np.log1p(y_true_clipped)
    log_pred = np.log1p(y_pred_clipped)
    rmsle = float(root_mean_squared_error(log_true, log_pred))

    # 5. MAPE (%): nhân 100 để hiển thị dạng %
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)

    return {
        "Dataset": dataset_name,
        "Model": model_name,
        "R2": round(r2, 4),
        "RMSE": round(rmse, 2),
        "RMSLE": round(rmsle, 4),
        "MAE": round(mae, 2),
        "MAPE (%)": round(mape, 2),
    }


def print_metrics_table(metrics_list, title="BẢNG CHỈ SỐ ĐÁNH GIÁ MÔ HÌNH"):
    """In danh sách kết quả dạng bảng Markdown đẹp mắt."""
    df_metrics = pd.DataFrame(metrics_list)
    print("\n" + "=" * 80)
    print(f"{title:^80}")
    print("=" * 80)
    print(df_metrics.to_string(index=False))
    print("=" * 80 + "\n")
    return df_metrics
