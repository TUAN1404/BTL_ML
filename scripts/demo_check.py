"""Kiểm tra sẵn sàng trước khi bảo vệ đồ án (Demo Readiness Check).

Kiểm tra:
1. Đủ 2 file `models/d1_best_pipeline.pkl` và `models/d2_best_pipeline.pkl`.
2. `app.py` không còn ở chế độ Fallback cho cả 2 thị trường.
3. Random Sample chạy 20 mẫu ngẫu nhiên cho cả 2 thị trường không crash, trả thang gốc + khoảng dự đoán hợp lệ.
4. `zipcode` lạ (`99999`) cho King County không crash.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import app


def main() -> int:
    failures: list[str] = []

    for key in ("d1", "d2"):
        cfg = app.MARKET_CONFIGS[key]
        pkl_path = cfg["model_path"]
        if not os.path.exists(pkl_path):
            failures.append(f"Thiếu file checkpoint: {pkl_path}")
            continue

        bundle = app.load_model_and_metadata(key)
        model = bundle["model"]
        model_name = bundle["model_name"]
        is_fallback = bundle["is_fallback"]
        metrics_row = bundle["metrics"]
        if is_fallback:
            failures.append(f"{key}: app.py vẫn đang ở chế độ Fallback ({model_name})")
        else:
            print(f"[OK] {key}: Đang nạp '{model_name}' (Fallback={is_fallback})")

        df_test = pd.read_csv(cfg["test_path"])
        dtypes_map = {col: df_test[col].dtype for col in cfg["feature_cols"]}
        sample_df = df_test.sample(n=min(20, len(df_test)), random_state=42)
        rmsle = float(metrics_row.get("RMSLE", 0.25)) if metrics_row else 0.25

        for idx, row in sample_df.iterrows():
            try:
                pred = app.predict_single_house(
                    model, row[cfg["feature_cols"]].to_dict(), cfg["feature_cols"], dtypes_map
                )
                lower, upper = app.compute_prediction_interval(pred, rmsle)
                if not (np.isfinite(pred) and 0.0 <= lower <= pred <= upper):
                    failures.append(f"{key} row={idx}: giá trị dự đoán/khoảng không hợp lệ ({lower}, {pred}, {upper})")
            except Exception as exc:
                failures.append(f"{key} row={idx}: crash {type(exc).__name__}: {exc}")

        print(f"[OK] {key}: 20 mẫu Random Sample dự đoán thành công không crash.")

        if key == "d1":
            unseen = sample_df.iloc[0][cfg["feature_cols"]].to_dict()
            unseen["zipcode"] = 99999
            try:
                pred_unseen = app.predict_single_house(model, unseen, cfg["feature_cols"], dtypes_map)
                if not np.isfinite(pred_unseen) or pred_unseen <= 0:
                    failures.append(f"d1 zipcode=99999 trả giá trị bất thường: {pred_unseen}")
                else:
                    print(f"[OK] d1: zipcode lạ (99999) không crash (pred={pred_unseen:,.2f} USD)")
            except Exception as exc:
                failures.append(f"d1 zipcode=99999 crash: {type(exc).__name__}: {exc}")

    if failures:
        print("\n[FAIL] Demo check phát hiện lỗi:")
        for err in failures:
            print(f"  - {err}")
        return 1

    print("\n[PASS] Hệ thống sẵn sàng cho phiên Demo bảo vệ.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
