"""Gộp các chương báo cáo (Chương 1–6) thành một tài liệu hoàn chỉnh.

Tính năng:
- Gộp `chuong_1_2_3_tuan.md`, `chuong_4_dung.md`, `chuong_5_tung.md` (chèn trang placeholder
  rõ ràng nếu chưa có), `chuong_6_hung.md`.
- Tự sinh Mục lục, Danh mục bảng biểu, Danh mục hình vẽ và đánh số liên tục.
- Xuất `.md` (và `.docx` nếu có `pandoc` hoặc `python-docx`; nếu không có thì ghi rõ giới hạn).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAPTERS_DIR = os.path.join(ROOT_DIR, "reports", "chapters")
DEFAULT_OUT_MD = os.path.join(ROOT_DIR, "reports", "BAO_CAO_TONG_HOP.md")
DEFAULT_OUT_DOCX = os.path.join(ROOT_DIR, "reports", "BAO_CAO_TONG_HOP.docx")

CHAPTER_SPECS = [
    ("chuong_1_2_3_tuan.md", "Chương 1, 2 & 3 (Tuấn)"),
    ("chuong_4_dung.md", "Chương 4 (Dũng)"),
    ("chuong_5_tung.md", "Chương 5 (Tùng)"),
    ("chuong_6_hung.md", "Chương 6 (Hùng)"),
]


def _slugify(title: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", title.lower()).strip()
    return re.sub(r"[\s_]+", "-", slug)


def _extract_toc_tables_figures(merged_body: str) -> tuple[list[str], list[str], list[str]]:
    toc_lines: list[str] = []
    table_lines: list[str] = []
    figure_lines: list[str] = []

    table_idx = 0
    fig_idx = 0
    in_code_block = False

    for line in merged_body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue

        heading_match = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            indent = "  " * (level - 1)
            toc_lines.append(f"{indent}- [{title}](#{_slugify(title)})")

        if re.match(r"^(?:\*\*)?Bảng\s+\d+", stripped, re.IGNORECASE):
            table_idx += 1
            table_lines.append(f"{table_idx}. {stripped.strip('*')}")

        img_match = re.search(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if img_match or re.match(r"^(?:\*\*)?Hình\s+\d+", stripped, re.IGNORECASE):
            fig_idx += 1
            caption = img_match.group(1) if img_match else stripped.strip("*")
            figure_lines.append(f"{fig_idx}. {caption or 'Hình minh họa'}")

    return toc_lines, table_lines, figure_lines


def build_merged_markdown(chapters_dir: str = CHAPTERS_DIR) -> str:
    sections: list[str] = []
    missing_chapters: list[str] = []

    for filename, label in CHAPTER_SPECS:
        path = os.path.join(chapters_dir, filename)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                sections.append(f.read().strip())
        else:
            missing_chapters.append(filename)
            sections.append(
                f"# {label.upper()} — [CHƯA BÀN GIAO]\n\n"
                f"> **[Placeholder — Chờ bàn giao]:** Chưa tìm thấy file `{filename}` trong `reports/chapters/`. "
                "Trang này được chèn tự động để giữ nguyên cấu trúc liên tục của báo cáo tổng hợp."
            )

    body = "\n\n---\n\n".join(sections)
    toc_lines, table_lines, figure_lines = _extract_toc_tables_figures(body)

    header_parts = [
        "# BÁO CÁO ĐỒ ÁN MÔN HỌC: HỌC MÁY (PTIT)",
        "## Đề tài: Dự đoán giá bất động sản (King County & Indian Urban Housing)",
        "",
        f"> **Trạng thái gộp:** {'Đầy đủ 4 phần' if not missing_chapters else 'Thiếu: ' + ', '.join(missing_chapters)}",
        "",
        "## MỤC LỤC TỰ ĐỘNG",
        *(toc_lines or ["- (Chưa có đề mục)"]),
        "",
        "## DANH MỤC BẢNG BIỂU",
        *(table_lines or ["1. (Chưa phát hiện tiêu đề dạng 'Bảng X' trong văn bản)"]),
        "",
        "## DANH MỤC HÌNH VẼ",
        *(figure_lines or ["1. (Chưa phát hiện hình vẽ/caption dạng 'Hình X' trong văn bản)"]),
        "",
        "---",
        "",
        body,
        "",
    ]
    return "\n".join(header_parts)


def try_export_docx(md_path: str, docx_path: str) -> tuple[bool, str]:
    pandoc_bin = shutil.which("pandoc")
    if pandoc_bin:
        proc = subprocess.run(
            [pandoc_bin, md_path, "-o", docx_path],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return True, f"Xuất DOCX thành công bằng pandoc: {docx_path}"
        return False, f"pandoc lỗi (exit={proc.returncode}): {proc.stderr.strip()}"

    try:
        import docx  # type: ignore  # noqa: F401
    except ImportError:
        return (
            False,
            "Không tìm thấy `pandoc` hoặc `python-docx` trong môi trường; chỉ xuất bản `.md` "
            "(cài `python-docx` hoặc `pandoc` để xuất `.docx`).",
        )

    doc = docx.Document()
    with open(md_path, encoding="utf-8") as f:
        for line in f:
            doc.add_paragraph(line.rstrip("\n"))
    doc.save(docx_path)
    return True, f"Xuất DOCX thành công bằng python-docx: {docx_path}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Gộp các chương báo cáo thành 1 file hoàn chỉnh.")
    parser.add_argument("--out-md", default=DEFAULT_OUT_MD, help="Đường dẫn file Markdown đầu ra")
    parser.add_argument("--out-docx", default=DEFAULT_OUT_DOCX, help="Đường dẫn file DOCX đầu ra")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
    merged = build_merged_markdown()
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(merged)
    print(f"[OK] Đã xuất báo cáo Markdown: {args.out_md}")

    ok_docx, msg = try_export_docx(args.out_md, args.out_docx)
    print(f"[{'OK' if ok_docx else 'INFO'}] {msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
