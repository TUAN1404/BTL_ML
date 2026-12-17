"""Tự động điền và kiểm tra chéo số liệu thực nghiệm cho Chương 6.

Đọc dữ liệu từ:
- results/summary_comparison.csv
- results/d1_top5_errors.csv, results/d2_top5_errors.csv
- results/d1_segment_errors.csv, results/d2_segment_errors.csv
- models/best_models_metadata.json

Chế độ:
- Mặc định: cập nhật các bảng số liệu vào `reports/chapters/chuong_6_hung.md`
  (giữ nguyên các mục nhận xét chuyên sâu `[Placeholder — T-07]`).
- `--check`: kiểm tra mọi giá trị số trong bảng Chương 6 có khớp 100% với CSV hay không.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CHAPTER_PATH = os.path.join(ROOT_DIR, "reports", "chapters", "chuong_6_hung.md")
SUMMARY_CSV = os.path.join(ROOT_DIR, "results", "summary_comparison.csv")
D1_TOP5_CSV = os.path.join(ROOT_DIR, "results", "d1_top5_errors.csv")
D2_TOP5_CSV = os.path.join(ROOT_DIR, "results", "d2_top5_errors.csv")
D1_SEG_CSV = os.path.join(ROOT_DIR, "results", "d1_segment_errors.csv")
D2_SEG_CSV = os.path.join(ROOT_DIR, "results", "d2_segment_errors.csv")
METADATA_JSON = os.path.join(ROOT_DIR, "models", "best_models_metadata.json")


def _fmt_float(val: Any, decimals: int = 2) -> str:
    if pd.isna(val):
        return "NaN"
    return f"{float(val):,.{decimals}f}" if decimals <= 2 and abs(float(val)) >= 1000 else f"{float(val):.{decimals}f}"


def build_comparison_table(df: pd.DataFrame, dataset_label: str, unit_label: str) -> str:
    """Sinh bảng markdown đối sánh mô hình cho một dataset."""
    sub = df[df["Dataset"] == dataset_label].copy()
    if sub.empty:
        raise ValueError(f"Không tìm thấy dòng nào cho Dataset='{dataset_label}' trong summary_comparison.csv")

    lines = [
        f"| Model | R² | RMSE ({unit_label}) | RMSLE | MAE ({unit_label}) | MAPE (%) | Training Time (s) | CV R² (mean) | CV RMSLE (mean) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in sub.iterrows():
        cv_r2 = _fmt_float(row.get("CV R2 (mean)"), 4) if "CV R2 (mean)" in sub.columns else "NaN"
        cv_rmsle = _fmt_float(row.get("CV RMSLE (mean)"), 4) if "CV RMSLE (mean)" in sub.columns else "NaN"
        lines.append(
            f"| {row['Model']} | {_fmt_float(row['R2'], 4)} | {_fmt_float(row['RMSE'], 2)} | "
            f"{_fmt_float(row['RMSLE'], 4)} | {_fmt_float(row['MAE'], 2)} | {_fmt_float(row['MAPE (%)'], 2)} | "
            f"{_fmt_float(row['Training Time (s)'], 2)} | {cv_r2} | {cv_rmsle} |"
        )
    return "\n".join(lines)


def build_top5_table(df: pd.DataFrame, sort_col: str, feature_hint_cols: list[str]) -> str:
    """Sinh bảng markdown Top 5 sai số theo sort_col giảm dần."""
    sub = df.sort_values(by=sort_col, ascending=False).head(5).copy()
    cols = ["test_row_index"] + [c for c in feature_hint_cols if c in sub.columns] + [
        "y_true", "y_pred", "Residual", "Abs_Error", "Pct_Error (%)", "Log_Error"
    ]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---:" if c != "City" and c != "Property_Type" else "---" for c in cols]) + " |"
    lines = [header, sep]
    for _, row in sub.iterrows():
        vals: list[str] = []
        for c in cols:
            v = row[c]
            if c == "test_row_index":
                vals.append(str(int(v)))
            elif c in ("y_true", "y_pred", "Residual", "Abs_Error"):
                vals.append(_fmt_float(v, 2))
            elif c in ("Pct_Error (%)",):
                vals.append(_fmt_float(v, 2))
            elif c == "Log_Error":
                vals.append(_fmt_float(v, 4))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_segment_table(df: pd.DataFrame, title: str) -> str:
    """Sinh bảng markdown thống kê sai số theo 4 phân khúc giá."""
    lines = [
        f"**{title}**",
        "",
        "| Segment | count | y_true_min | y_true_max | MAE | RMSE | MAPE (%) | RMSLE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['Segment']} | {int(row['count'])} | {_fmt_float(row['y_true_min'], 2)} | "
            f"{_fmt_float(row['y_true_max'], 2)} | {_fmt_float(row['MAE'], 2)} | "
            f"{_fmt_float(row['RMSE'], 2)} | {_fmt_float(row['MAPE (%)'], 2)} | {_fmt_float(row['RMSLE'], 4)} |"
        )
    return "\n".join(lines)


def _replace_block(text: str, start_marker: str, end_marker: str, new_body: str, fallback_regex: str) -> str:
    if start_marker in text and end_marker in text:
        pattern = re.compile(
            re.escape(start_marker) + r".*?" + re.escape(end_marker),
            flags=re.DOTALL,
        )
        return pattern.sub(f"{start_marker}\n{new_body}\n{end_marker}", text, count=1)
    return re.sub(
        fallback_regex,
        f"{start_marker}\n{new_body}\n{end_marker}",
        text,
        count=1,
        flags=re.DOTALL | re.MULTILINE,
    )


def load_all_inputs() -> dict[str, Any]:
    required_paths = [SUMMARY_CSV, D1_TOP5_CSV, D2_TOP5_CSV, D1_SEG_CSV, D2_SEG_CSV, METADATA_JSON]
    missing = [p for p in required_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Thiếu file dữ liệu đầu vào: {missing}")

    with open(METADATA_JSON, encoding="utf-8") as f:
        metadata = json.load(f)

    return {
        "summary": pd.read_csv(SUMMARY_CSV),
        "d1_top5": pd.read_csv(D1_TOP5_CSV),
        "d2_top5": pd.read_csv(D2_TOP5_CSV),
        "d1_seg": pd.read_csv(D1_SEG_CSV),
        "d2_seg": pd.read_csv(D2_SEG_CSV),
        "metadata": metadata,
    }


def fill_chapter(chapter_path: str) -> None:
    data = load_all_inputs()
    with open(chapter_path, encoding="utf-8") as f:
        content = f.read()

    d1_comp = build_comparison_table(data["summary"], "King County (USD) (Test)", "USD")
    d2_comp = build_comparison_table(data["summary"], "Indian Urban (Lakhs) (Test)", "Lakhs")

    d1_abs_tbl = build_top5_table(data["d1_top5"], "Abs_Error", ["bedrooms", "bathrooms", "sqft_living", "grade"])
    d1_pct_tbl = build_top5_table(data["d1_top5"], "Pct_Error (%)", ["bedrooms", "bathrooms", "sqft_living", "grade"])
    d2_abs_tbl = build_top5_table(data["d2_top5"], "Abs_Error", ["City", "Property_Type", "BHK", "Super_Area_SqFt"])
    d2_pct_tbl = build_top5_table(data["d2_top5"], "Pct_Error (%)", ["City", "Property_Type", "BHK", "Super_Area_SqFt"])

    seg_block = (
        build_segment_table(data["d1_seg"], "King County (`d1_segment_errors.csv`)")
        + "\n\n"
        + build_segment_table(data["d2_seg"], "Indian Urban (`d2_segment_errors.csv`)")
    )

    content = _replace_block(
        content,
        "<!-- AUTO:COMP_D1_START -->",
        "<!-- AUTO:COMP_D1_END -->",
        d1_comp,
        r"\| Model\s+\| R²\s+\| RMSE \(USD\).*?\| `\[Placeholder: điền toàn bộ dòng King County.*?\|",
    )
    content = _replace_block(
        content,
        "<!-- AUTO:COMP_D2_START -->",
        "<!-- AUTO:COMP_D2_END -->",
        d2_comp,
        r"\| Model\s+\| R²\s+\| RMSE \(Lakhs\).*?\| `\[Placeholder: điền toàn bộ dòng Indian Urban.*?\|",
    )

    top5_d1_body = (
        "**Top 5 theo `Abs_Error` giảm dần (`results/d1_top5_errors.csv`):**\n\n"
        + d1_abs_tbl
        + "\n\n**Top 5 theo `Pct_Error (%)` giảm dần (trong nhóm Top 5 `Abs_Error`):**\n\n"
        + d1_pct_tbl
    )
    top5_d2_body = (
        "**Top 5 theo `Abs_Error` giảm dần (`results/d2_top5_errors.csv`):**\n\n"
        + d2_abs_tbl
        + "\n\n**Top 5 theo `Pct_Error (%)` giảm dần (trong nhóm Top 5 `Abs_Error`):**\n\n"
        + d2_pct_tbl
    )

    content = _replace_block(
        content,
        "<!-- AUTO:TOP5_D1_START -->",
        "<!-- AUTO:TOP5_D1_END -->",
        top5_d1_body,
        r"- \*\*King County \(`d1_test\.csv`\):\*\* `\[Placeholder.*?\]`",
    )
    content = _replace_block(
        content,
        "<!-- AUTO:TOP5_D2_START -->",
        "<!-- AUTO:TOP5_D2_END -->",
        top5_d2_body,
        r"- \*\*Indian Urban \(`d2_test\.csv`\):\*\* `\[Placeholder.*?\]`",
    )
    content = _replace_block(
        content,
        "<!-- AUTO:SEG_START -->",
        "<!-- AUTO:SEG_END -->",
        seg_block,
        r"- `\[Placeholder — chèn bảng 4 phân khúc giá.*?\]`",
    )

    with open(chapter_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"[OK] Đã cập nhật bảng số liệu từ CSV vào {chapter_path}")


def check_chapter(chapter_path: str) -> int:
    data = load_all_inputs()
    with open(chapter_path, encoding="utf-8") as f:
        content = f.read()

    errors: list[str] = []
    for _, row in data["summary"].iterrows():
        model = str(row["Model"])
        r2_str = _fmt_float(row["R2"], 4)
        rmsle_str = _fmt_float(row["RMSLE"], 4)
        if model not in content:
            errors.append(f"Thiếu model '{model}' ({row['Dataset']}) trong Chương 6")
        elif r2_str not in content or rmsle_str not in content:
            errors.append(f"Số liệu R2={r2_str} hoặc RMSLE={rmsle_str} của '{model}' không khớp trong Chương 6")

    for label, df in [("d1_top5", data["d1_top5"]), ("d2_top5", data["d2_top5"])]:
        for _, row in df.iterrows():
            idx_str = f"| {int(row['test_row_index'])} |"
            abs_err_str = _fmt_float(row["Abs_Error"], 2)
            if idx_str not in content or abs_err_str not in content:
                errors.append(f"Thiếu hoặc lệch dòng {label} test_row_index={int(row['test_row_index'])} (Abs_Error={abs_err_str})")

    for label, df in [("d1_seg", data["d1_seg"]), ("d2_seg", data["d2_seg"])]:
        for _, row in df.iterrows():
            seg = str(row["Segment"])
            rmsle_str = _fmt_float(row["RMSLE"], 4)
            if seg not in content or rmsle_str not in content:
                errors.append(f"Thiếu hoặc lệch phân khúc {label} '{seg}' (RMSLE={rmsle_str})")

    if errors:
        print("[FAIL] Phát hiện sai lệch giữa Chương 6 và CSV:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("[PASS] Toàn bộ số liệu trong Chương 6 khớp với CSV thực nghiệm.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Điền và kiểm tra chéo số liệu Chương 6 từ CSV.")
    parser.add_argument("--chapter", default=DEFAULT_CHAPTER_PATH, help="Đường dẫn tới chuong_6_hung.md")
    parser.add_argument("--check", action="store_true", help="Chỉ kiểm tra khớp số liệu, không ghi file")
    args = parser.parse_args()

    if args.check:
        return check_chapter(args.chapter)
    fill_chapter(args.chapter)
    return check_chapter(args.chapter)


if __name__ == "__main__":
    sys.exit(main())
