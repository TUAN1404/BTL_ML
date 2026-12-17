"""Generate and execute notebooks/03_advanced_models.ipynb.

The notebook reads the measured outputs already written by main.py and
common/models/neural_boost.py. It does not retrain models, so it runs in seconds.
"""

from __future__ import annotations

import os
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

os.environ.setdefault("MPLBACKEND", "Agg")

BASE_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = BASE_DIR / "notebooks" / "03_advanced_models.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str):
    return nbf.v4.new_code_cell(text.strip("\n"))


def build_notebook():
    cells = [
        md("""
# 03 - Mô hình nâng cao: MLP, XGBoost, LightGBM

Notebook này đọc kết quả đã đo được từ `main.py --save-best-models`,
`common/models/neural_boost.py` và `scripts/error_analysis.py`.
Notebook không huấn luyện lại mô hình nên chạy trong vài giây.
"""),
        code("""
import json
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

BASE_DIR = Path.cwd()
if not (BASE_DIR / "common").exists():
    BASE_DIR = BASE_DIR.parent
sys.path.insert(0, str(BASE_DIR))

RESULTS = BASE_DIR / "results"
FIGURES = RESULTS / "figures"
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 180)
pd.set_option("display.max_colwidth", 120)
"""),
        md("## 1. Bảng so sánh 9 mô hình trên tập test"),
        code("""
summary = pd.read_csv(RESULTS / "summary_comparison.csv")
cols = ["Dataset", "Model", "R2", "RMSE", "RMSLE", "MAE", "MAPE (%)", "Training Time (s)"]
summary[cols]
"""),
        md("## 2. Kết quả riêng của nhóm mô hình nâng cao"),
        code("""
neural = pd.read_csv(RESULTS / "neural_boost_results.csv")
neural
"""),
        md("## 3. Tinh chỉnh siêu tham số, early stopping và hội tụ của MLP"),
        code("""
with open(RESULTS / "neural_boost_experiments_summary.json", encoding="utf-8") as f:
    exp_summary = json.load(f)

rows = []
for dataset_tag, models in exp_summary.items():
    for model_name, info in models.items():
        row = {
            "Dataset": dataset_tag,
            "Model": model_name,
            "Tuning time (s)": info.get("tuning_time_s"),
        }
        if "early_stopping" in info:
            row["Best iteration"] = info["early_stopping"]["best_iteration"]
            row["Best val RMSLE"] = info["early_stopping"]["best_val_rmsle"]
        if "convergence" in info:
            row["Epochs run"] = info["convergence"]["n_iter"]
            row["Best val R2 (log1p)"] = info["convergence"].get("best_val_r2")
            row["Best val epoch"] = info["convergence"].get("best_val_epoch")
        rows.append(row)

tuning_df = pd.DataFrame(rows)
tuning_df
"""),
        code("""
for dataset_tag, models in exp_summary.items():
    for model_name, info in models.items():
        print(f"{dataset_tag} | {model_name}")
        print("  best_params:", json.dumps(info["best_params"], ensure_ascii=False))
"""),
        md("## 4. Đường cong loss và early stopping của MLP"),
        code("""
display(Image(filename=str(FIGURES / "d1_mlp_loss_curve.png")))
display(Image(filename=str(FIGURES / "d2_mlp_loss_curve.png")))
"""),
        md("## 5. So sánh độ biến động 5-Fold CV"),
        code("""
display(Image(filename=str(FIGURES / "d1_adv_cv_variance.png")))
display(Image(filename=str(FIGURES / "d2_adv_cv_variance.png")))
"""),
        md("## 6. Độ quan trọng đặc trưng (top 8 theo gain) của XGBoost và LightGBM"),
        code("""
importances = pd.read_csv(RESULTS / "neural_boost_feature_importances.csv")

for (dataset, model), grp in importances.groupby(["Dataset", "Model"], sort=False):
    top = grp.sort_values("Importance", ascending=False).head(8).copy()
    top["Share (%)"] = (top["Importance"] * 100).round(2)
    print(f"{dataset} | {model}")
    print(f"  Top-4 cumulative share: {top.head(4)['Importance'].sum() * 100:.2f}%")
    print(f"  Top-8 cumulative share: {top['Importance'].sum() * 100:.2f}%")
    display(top[["Feature", "Importance", "Share (%)"]].reset_index(drop=True))
"""),
        code("""
display(Image(filename=str(FIGURES / "d1_xgb_feature_importance.png")))
display(Image(filename=str(FIGURES / "d1_lgbm_feature_importance.png")))
display(Image(filename=str(FIGURES / "d2_xgb_feature_importance.png")))
display(Image(filename=str(FIGURES / "d2_lgbm_feature_importance.png")))
"""),
        md("## 7. Biểu đồ so sánh R2 và RMSLE"),
        code("""
display(Image(filename=str(FIGURES / "summary_comparison_r2.png")))
display(Image(filename=str(FIGURES / "summary_comparison_rmsle.png")))
"""),
        md("## 8. Dự đoán so với thực tế, phần dư và sai số theo phân khúc giá"),
        code("""
for tag in ["d1", "d2"]:
    display(Image(filename=str(FIGURES / f"{tag}_best_adv_pred_vs_actual.png")))
    display(Image(filename=str(FIGURES / f"{tag}_best_adv_residuals.png")))
"""),
        code("""
for tag in ["d1", "d2"]:
    seg = pd.read_csv(RESULTS / f"{tag}_segment_errors.csv")
    print(f"Sai số theo phân khúc giá: {tag}")
    display(seg)
"""),
        md("## 9. Mô hình được chọn cho từng bộ dữ liệu"),
        code("""
with open(BASE_DIR / "models" / "best_models_metadata.json", encoding="utf-8") as f:
    metadata = json.load(f)
metadata
"""),
    ]
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def main():
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(BASE_DIR)}})
    client.execute()
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"[OK] Wrote and executed notebook: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
