"""Unit tests cho scripts/build_report.py (chèn placeholder khi thiếu chương, mục lục, đánh số)."""

from __future__ import annotations

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts import build_report


def test_build_merged_markdown_with_missing_chuong5(tmp_path):
    chapters_dir = tmp_path / "chapters"
    chapters_dir.mkdir(parents=True, exist_ok=True)

    (chapters_dir / "chuong_1_2_3_tuan.md").write_text(
        "# CHƯƠNG 1: GIỚI THIỆU\n\n**Bảng 1.1: Mô tả dữ liệu**\n\n![Hình 1.1: Phân phối giá](fig1.png)\n",
        encoding="utf-8",
    )
    (chapters_dir / "chuong_4_dung.md").write_text(
        "# CHƯƠNG 4: TREE MODELS\n\n**Bảng 4.1: Kết quả cây**\n\n![Hình 4.1: Overfitting](fig4.png)\n",
        encoding="utf-8",
    )
    (chapters_dir / "chuong_6_hung.md").write_text(
        "# CHƯƠNG 6: ĐÁNH GIÁ\n\n**Bảng 6.1: Đối sánh**\n\n![Hình 6.1: So sánh R2](fig6.png)\n",
        encoding="utf-8",
    )

    merged = build_report.build_merged_markdown(str(chapters_dir))
    out_md = tmp_path / "BAO_CAO_TEST.md"
    out_md.write_text(merged, encoding="utf-8")

    assert out_md.exists() and out_md.stat().st_size > 0
    assert "Thiếu: chuong_5_tung.md" in merged
    assert "[Placeholder — Chờ bàn giao]" in merged
    assert "## MỤC LỤC TỰ ĐỘNG" in merged
    assert "## DANH MỤC BẢNG BIỂU" in merged
    assert "## DANH MỤC HÌNH VẼ" in merged
    assert "1. Bảng 1.1: Mô tả dữ liệu" in merged
    assert "2. Bảng 4.1: Kết quả cây" in merged
    assert "3. Bảng 6.1: Đối sánh" in merged
    assert "1. Hình 1.1: Phân phối giá" in merged
    assert "2. Hình 4.1: Overfitting" in merged
    assert "3. Hình 6.1: So sánh R2" in merged
