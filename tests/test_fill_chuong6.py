"""Unit tests cho scripts/fill_chuong6.py (sinh bảng, kiểm tra khớp, test âm tính, thiếu CSV)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pandas as pd
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts import fill_chuong6


def _setup_mock_inputs(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    models_dir = tmp_path / "models"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = results_dir / "summary_comparison.csv"
    pd.DataFrame(
        [
            {
                "Dataset": "King County (USD) (Test)",
                "Model": "Random Forest (Tuned)",
                "R2": 0.8765,
                "RMSE": 130900.70,
                "RMSLE": 0.1778,
                "MAE": 69924.12,
                "MAPE (%)": 12.61,
                "Training Time (s)": 5.06,
                "CV R2 (mean)": 0.8610,
                "CV RMSLE (mean)": 0.1850,
            },
            {
                "Dataset": "Indian Urban (Lakhs) (Test)",
                "Model": "Random Forest (Tuned)",
                "R2": 0.7563,
                "RMSE": 74.18,
                "RMSLE": 0.2984,
                "MAE": 33.17,
                "MAPE (%)": 24.29,
                "Training Time (s)": 1.90,
                "CV R2 (mean)": 0.7400,
                "CV RMSLE (mean)": 0.3100,
            },
        ]
    ).to_csv(summary_csv, index=False)

    d1_top5 = results_dir / "d1_top5_errors.csv"
    pd.DataFrame(
        [
            {
                "bedrooms": 4,
                "bathrooms": 3.0,
                "sqft_living": 4200,
                "grade": 11,
                "test_row_index": 146,
                "y_true": 3070000.0,
                "y_pred": 1389290.0,
                "Residual": 1680710.0,
                "Abs_Error": 1680710.0,
                "Pct_Error (%)": 54.75,
                "Log_Error": 0.7929,
            }
        ]
    ).to_csv(d1_top5, index=False)

    d2_top5 = results_dir / "d2_top5_errors.csv"
    pd.DataFrame(
        [
            {
                "City": "Mumbai",
                "Property_Type": "Villa",
                "BHK": 4,
                "Super_Area_SqFt": 3200.0,
                "test_row_index": 8030,
                "y_true": 3334.92,
                "y_pred": 879.10,
                "Residual": 2455.82,
                "Abs_Error": 2455.82,
                "Pct_Error (%)": 73.64,
                "Log_Error": 1.3325,
            }
        ]
    ).to_csv(d2_top5, index=False)

    d1_seg = results_dir / "d1_segment_errors.csv"
    pd.DataFrame(
        [
            {
                "Segment": "Thấp (Q1)",
                "count": 100,
                "y_true_min": 78000.0,
                "y_true_max": 320000.0,
                "MAE": 37169.83,
                "RMSE": 54602.86,
                "MAPE (%)": 16.59,
                "RMSLE": 0.2119,
            }
        ]
    ).to_csv(d1_seg, index=False)

    d2_seg = results_dir / "d2_segment_errors.csv"
    pd.DataFrame(
        [
            {
                "Segment": "Siêu sang (Q4)",
                "count": 100,
                "y_true_min": 175.73,
                "y_true_max": 3334.92,
                "MAE": 76.93,
                "RMSE": 141.24,
                "MAPE (%)": 21.59,
                "RMSLE": 0.3389,
            }
        ]
    ).to_csv(d2_seg, index=False)

    meta_json = models_dir / "best_models_metadata.json"
    meta_json.write_text(json.dumps({"d1": {"model_name": "Random Forest (Tuned)"}}), encoding="utf-8")

    monkeypatch.setattr(fill_chuong6, "SUMMARY_CSV", str(summary_csv))
    monkeypatch.setattr(fill_chuong6, "D1_TOP5_CSV", str(d1_top5))
    monkeypatch.setattr(fill_chuong6, "D2_TOP5_CSV", str(d2_top5))
    monkeypatch.setattr(fill_chuong6, "D1_SEG_CSV", str(d1_seg))
    monkeypatch.setattr(fill_chuong6, "D2_SEG_CSV", str(d2_seg))
    monkeypatch.setattr(fill_chuong6, "METADATA_JSON", str(meta_json))

    chapter_path = tmp_path / "chuong_6_test.md"
    chapter_path.write_text(
        "# CHƯƠNG 6\n\n"
        "| Model | R² | RMSE (USD) |\n"
        "| --- | --- | --- |\n"
        "| `[Placeholder: điền toàn bộ dòng King County từ results/summary_comparison.csv sau T-03]` | — | — |\n\n"
        "| Model | R² | RMSE (Lakhs) |\n"
        "| --- | --- | --- |\n"
        "| `[Placeholder: điền toàn bộ dòng Indian Urban từ results/summary_comparison.csv sau T-03]` | — | — |\n\n"
        "- **King County (`d1_test.csv`):** `[Placeholder — chèn bảng]`\n"
        "- **Indian Urban (`d2_test.csv`):** `[Placeholder — chèn bảng]`\n\n"
        "- `[Placeholder — chèn bảng 4 phân khúc giá]`\n",
        encoding="utf-8",
    )
    return chapter_path


def test_fill_and_check_positive(tmp_path, monkeypatch):
    chapter_path = _setup_mock_inputs(tmp_path, monkeypatch)
    fill_chuong6.fill_chapter(str(chapter_path))

    text = chapter_path.read_text(encoding="utf-8")
    assert "Random Forest (Tuned)" in text
    assert "0.8765" in text
    assert "1,680,710.00" in text
    assert "2,455.82" in text
    assert fill_chuong6.check_chapter(str(chapter_path)) == 0


def test_check_negative_detects_modified_number(tmp_path, monkeypatch, capsys):
    chapter_path = _setup_mock_inputs(tmp_path, monkeypatch)
    fill_chuong6.fill_chapter(str(chapter_path))

    # Sửa sai 1 con số R2 của D1 từ 0.8765 -> 0.9999
    corrupted = chapter_path.read_text(encoding="utf-8").replace("0.8765", "0.9999", 1)
    chapter_path.write_text(corrupted, encoding="utf-8")

    exit_code = fill_chuong6.check_chapter(str(chapter_path))
    captured = capsys.readouterr()
    assert exit_code != 0
    assert "0.8765" in captured.out


def test_fill_raises_clear_error_when_csv_missing(tmp_path, monkeypatch):
    missing_path = tmp_path / "results" / "summary_comparison.csv"
    monkeypatch.setattr(fill_chuong6, "SUMMARY_CSV", str(missing_path))
    with pytest.raises(FileNotFoundError, match="Thiếu file dữ liệu đầu vào"):
        fill_chuong6.load_all_inputs()


def test_cli_check_negative_exit_code_nonzero(tmp_path, monkeypatch):
    chapter_path = _setup_mock_inputs(tmp_path, monkeypatch)
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT_DIR, "scripts", "fill_chuong6.py"), "--chapter", str(chapter_path), "--check"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
