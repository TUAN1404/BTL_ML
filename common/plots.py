"""Thư viện vẽ đồ thị trực quan dùng chung cho toàn bộ dự án Dự đoán giá bất động sản.
File: common/plots.py
Tác giả phụ trách: Dũng (Tree Models & Visualization Lead)

Danh sách các biểu đồ hỗ trợ:
1. plot_predicted_vs_actual : Biểu đồ Giá thực tế vs Giá dự đoán trên tập Test.
2. plot_residuals           : Biểu đồ phân tích phần dư (Residuals vs Predicted + Histogram/KDE).
3. plot_overfitting_curve   : Đường cong Overfitting (Train vs CV / Test theo max_depth).
4. plot_shallow_tree        : Trực quan hóa cây quyết định nông (max_depth=3).
5. plot_feature_importance  : Biểu đồ xếp hạng mức độ quan trọng đặc trưng (Feature Importance).
6. plot_model_comparison    : Biểu đồ cột đối sánh tổng hợp hiệu năng giữa các mô hình (Chương 6).
7. plot_cv_variance_comparison : So sánh độ ổn định (giảm phương sai) qua 5-Fold CV giữa các mô hình.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.tree import plot_tree


def configure_plot_style():
    """Thiết lập phong cách đồ thị chuẩn học thuật, hỗ trợ tốt tiếng Việt Unicode."""
    style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "ggplot"
    plt.style.use(style)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


configure_plot_style()


def _save_and_maybe_close(fig, save_path=None, show=False):
    """Lưu hình ảnh ra đĩa nếu có save_path và đóng figure để tránh rò rỉ bộ nhớ."""
    if save_path:
        parent = os.path.dirname(os.path.abspath(save_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    elif save_path:
        plt.close(fig)


def clean_feature_name(raw_name):
    """Làm gọn tiền tố ColumnTransformer (num__, cat__, ord__) để dễ đọc trên biểu đồ."""
    return re.sub(r"^(num|cat|ord)__", "", str(raw_name))


def aggregate_feature_importances(feature_names, importances, categorical_prefixes=None):
    """Gộp độ quan trọng của các cột One-Hot về tên đặc trưng gốc.

    Ví dụ: cat__zipcode_98004 + cat__zipcode_98112 + ... -> zipcode
           cat__City_Mumbai + cat__City_Delhi + ... -> City
    """
    if categorical_prefixes is None:
        categorical_prefixes = ["zipcode", "City", "Property_Type"]

    grouped = {}
    for raw_name, imp in zip(feature_names, importances):
        name = clean_feature_name(raw_name)
        matched_prefix = None
        for prefix in categorical_prefixes:
            if name == prefix or name.startswith(f"{prefix}_"):
                matched_prefix = prefix
                break
        key = matched_prefix if matched_prefix else name
        grouped[key] = grouped.get(key, 0.0) + float(imp)

    df_agg = (
        pd.DataFrame({"Feature": list(grouped.keys()), "Importance": list(grouped.values())})
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )
    return df_agg


def plot_predicted_vs_actual(
    y_true,
    y_pred,
    model_name="Model",
    dataset_name="Dataset",
    unit="",
    scale_factor=1.0,
    save_path=None,
    ax=None,
    show=False,
):
    """Vẽ biểu đồ phân tán Predicted vs Actual kèm đường lý tưởng y = y_hat và hộp chỉ số."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred_clip = np.clip(y_pred, 0.0, None)

    r2 = r2_score(y_true, y_pred)
    rmsle = root_mean_squared_error(np.log1p(np.clip(y_true, 0.0, None)), np.log1p(y_pred_clip))
    mae = mean_absolute_error(y_true, y_pred)

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(7.5, 6.2))
    else:
        fig = ax.figure

    yt = y_true / scale_factor
    yp = y_pred / scale_factor
    upper = max(np.percentile(yt, 99.7), np.percentile(yp, 99.7)) * 1.05

    ax.scatter(yt, yp, alpha=0.35, s=18, color="#2563EB", edgecolors="none", label="Điểm dự đoán (Test)")
    ax.plot([0, upper], [0, upper], color="#DC2626", linestyle="--", linewidth=2.0, label="Đường lý tưởng ($y = \\hat{y}$)")

    unit_label = f" ({unit})" if unit else ""
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel(f"Giá thực tế{unit_label}")
    ax.set_ylabel(f"Giá dự đoán{unit_label}")
    ax.set_title(f"{dataset_name}: Predicted vs Actual\n{model_name}")
    ax.legend(loc="upper left", frameon=True)

    mae_str = f"{mae:,.2f}" if mae < 1000 else f"{mae:,.0f}"
    metrics_box = f"$R^2$ = {r2:.4f}\nRMSLE = {rmsle:.4f}\nMAE = {mae_str}"
    ax.text(
        0.96,
        0.05,
        metrics_box,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#94A3B8", alpha=0.92),
    )

    if created_fig:
        fig.tight_layout()
        _save_and_maybe_close(fig, save_path=save_path, show=show)
    return fig, ax


def plot_residuals(
    y_true,
    y_pred,
    model_name="Model",
    dataset_name="Dataset",
    unit="",
    scale_factor=1.0,
    use_log_residual=False,
    save_path=None,
    show=False,
):
    """Vẽ bộ 2 biểu đồ phân tích phần dư:
    - Trái: Residuals vs Predicted (kiểm tra phương sai sai số).
    - Phải: Histogram + KDE + đường chuẩn Gaussian tham chiếu (kiểm định phân phối chuẩn).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if use_log_residual:
        pred_axis = np.log1p(np.clip(y_pred, 0.0, None))
        residuals = np.log1p(np.clip(y_true, 0.0, None)) - pred_axis
        x_label = "Giá dự đoán (thang $\\ln(1+\\hat{y})$)"
        r_label = "Phần dư log ($\\ln(1+y) - \\ln(1+\\hat{y})$)"
    else:
        pred_axis = y_pred / scale_factor
        residuals = (y_true - y_pred) / scale_factor
        unit_label = f" ({unit})" if unit else ""
        x_label = f"Giá dự đoán{unit_label}"
        r_label = f"Phần dư $y - \\hat{{y}}${unit_label}"

    mean_res = float(np.mean(residuals))
    std_res = float(np.std(residuals))
    skew_res = float(pd.Series(residuals).skew())

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Trái: Residuals vs Predicted
    axes[0].scatter(pred_axis, residuals, alpha=0.32, s=16, color="#0D9488", edgecolors="none")
    axes[0].axhline(0, color="#DC2626", linestyle="--", linewidth=1.8, label="Phần dư = 0")
    axes[0].axhline(mean_res, color="#F59E0B", linestyle=":", linewidth=1.6, label=f"Mean = {mean_res:.3f}")
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel(r_label)
    axes[0].set_title(f"Phần dư theo Giá dự đoán\n({model_name})")
    axes[0].legend(loc="upper right", frameon=True)

    # Phải: Phân phối phần dư (cắt đuôi 0.5% cực đoan để quan sát rõ phần thân phân phối)
    q_low, q_high = np.percentile(residuals, [0.5, 99.5])
    res_display = residuals[(residuals >= q_low) & (residuals <= q_high)]

    sns.histplot(
        res_display,
        bins=45,
        stat="density",
        kde=True,
        color="#3B82F6",
        alpha=0.45,
        ax=axes[1],
        label="Phân phối phần dư (KDE)",
    )

    # Đường chuẩn Gaussian lý thuyết N(mean, std)
    x_grid = np.linspace(q_low, q_high, 300)
    if std_res > 0:
        normal_pdf = (1.0 / (std_res * np.sqrt(2.0 * np.pi))) * np.exp(
            -0.5 * ((x_grid - mean_res) / std_res) ** 2
        )
        axes[1].plot(x_grid, normal_pdf, color="#DC2626", linestyle="--", linewidth=2.0, label="Chuẩn Gaussian lý thuyết")

    axes[1].axvline(0, color="#1E293B", linestyle="-", linewidth=1.2, alpha=0.8)
    axes[1].set_xlabel(r_label)
    axes[1].set_ylabel("Mật độ xác suất (Density)")
    axes[1].set_title(f"Kiểm định phân phối chuẩn của phần dư\n(Mean={mean_res:.3f}, Std={std_res:.3f}, Skew={skew_res:.2f})")
    axes[1].legend(loc="upper right", frameon=True)

    fig.suptitle(f"{dataset_name} — Chẩn đoán Phần dư ({model_name})", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_and_maybe_close(fig, save_path=save_path, show=show)
    return fig, axes


def plot_overfitting_curve(
    depths,
    train_scores,
    cv_scores=None,
    test_scores=None,
    metric_name="R²",
    dataset_name="Dataset",
    best_depth=None,
    save_path=None,
    ax=None,
    show=False,
):
    """Vẽ đường cong Overfitting: so sánh điểm số Train vs CV / Test theo độ sâu max_depth."""
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
    else:
        fig = ax.figure

    x_labels = ["None\n(Tự do)" if d is None else str(d) for d in depths]
    x_pos = np.arange(len(depths))

    ax.plot(x_pos, train_scores, marker="o", linewidth=2.3, color="#2563EB", label=f"Train {metric_name}")
    if cv_scores is not None:
        ax.plot(x_pos, cv_scores, marker="s", linewidth=2.3, color="#16A34A", label=f"5-Fold CV {metric_name}")
    if test_scores is not None:
        ax.plot(x_pos, test_scores, marker="^", linewidth=2.2, linestyle="--", color="#DC2626", label=f"Test {metric_name}")

    # Tô vùng khoảng cách generalization gap (Train - Val/Test)
    ref_scores = cv_scores if cv_scores is not None else test_scores
    if ref_scores is not None:
        ax.fill_between(
            x_pos,
            ref_scores,
            train_scores,
            color="#FCA5A5",
            alpha=0.22,
            label="Khoảng cách Overfitting (Train - Val/Test)",
        )

    # Đánh dấu điểm độ sâu tối ưu
    if best_depth is not None and best_depth in depths:
        best_idx = depths.index(best_depth)
        ax.axvline(best_idx, color="#7C3AED", linestyle=":", linewidth=2.0, label=f"Độ sâu tối ưu (max_depth={best_depth})")
        if ref_scores is not None:
            ax.scatter([best_idx], [ref_scores[best_idx]], color="#7C3AED", s=95, zorder=6)
            ax.annotate(
                f"Best={ref_scores[best_idx]:.4f}",
                xy=(best_idx, ref_scores[best_idx]),
                xytext=(best_idx + 0.3, ref_scores[best_idx] - 0.06),
                fontsize=9.5,
                fontweight="bold",
                color="#5B21B6",
                arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.2),
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Độ sâu tối đa của cây (max_depth)")
    ax.set_ylabel(f"Chỉ số {metric_name}")
    ax.set_title(f"{dataset_name}: Đường cong Quá khớp (Overfitting Curve) của Decision Tree")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)

    if created_fig:
        fig.tight_layout()
        _save_and_maybe_close(fig, save_path=save_path, show=show)
    return fig, ax


def plot_shallow_tree(
    tree_estimator,
    feature_names,
    max_depth=3,
    title="Trực quan hóa Cây quyết định nông (max_depth = 3)",
    save_path=None,
    figsize=(22, 10),
    show=False,
):
    """Trực quan hóa một cây quyết định nông (max_depth=3) minh họa cơ chế phân nhánh."""
    clean_names = [clean_feature_name(f) for f in feature_names]

    fig, ax = plt.subplots(figsize=figsize)
    plot_tree(
        tree_estimator,
        feature_names=clean_names,
        max_depth=max_depth,
        filled=True,
        rounded=True,
        precision=3,
        fontsize=9,
        impurity=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=15, fontweight="bold", pad=16)
    fig.tight_layout()
    _save_and_maybe_close(fig, save_path=save_path, show=show)
    return fig, ax


def plot_feature_importance(
    feature_names,
    importances,
    top_n=15,
    dataset_name="Dataset",
    model_name="Random Forest",
    aggregate_categorical=True,
    categorical_prefixes=None,
    save_path=None,
    ax=None,
    show=False,
):
    """Vẽ biểu đồ thanh ngang xếp hạng Top-N đặc trưng quan trọng nhất (Feature Importance)."""
    if aggregate_categorical:
        imp_df = aggregate_feature_importances(
            feature_names, importances, categorical_prefixes=categorical_prefixes
        )
    else:
        imp_df = (
            pd.DataFrame({
                "Feature": [clean_feature_name(f) for f in feature_names],
                "Importance": np.asarray(importances, dtype=float),
            })
            .sort_values(by="Importance", ascending=False)
            .reset_index(drop=True)
        )

    top_df = imp_df.head(top_n).iloc[::-1]

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(9.5, max(5.2, 0.42 * len(top_df))))
    else:
        fig = ax.figure

    palette = sns.color_palette("viridis", n_colors=len(top_df))
    bars = ax.barh(top_df["Feature"], top_df["Importance"] * 100.0, color=palette, edgecolor="#1E293B", linewidth=0.5)

    max_val = float(top_df["Importance"].max() * 100.0) if len(top_df) > 0 else 1.0
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{width:.2f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#1E293B",
        )

    ax.set_xlim(0, max_val * 1.18)
    ax.set_xlabel("Mức độ đóng góp giảm phương sai - Feature Importance (%)")
    ax.set_ylabel("Đặc trưng (Feature)")
    suffix = " (Gộp biến danh mục)" if aggregate_categorical else " (Chi tiết sau mã hóa)"
    ax.set_title(f"{dataset_name}: Top {len(top_df)} Đặc trưng quan trọng nhất\n{model_name}{suffix}")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    if created_fig:
        fig.tight_layout()
        _save_and_maybe_close(fig, save_path=save_path, show=show)
    return fig, ax, imp_df


def plot_model_comparison(
    results_df,
    metric="R2",
    dataset_col="Dataset",
    model_col="Model",
    title=None,
    save_path=None,
    figsize=(12.5, 6.0),
    show=False,
):
    """Vẽ biểu đồ cột đối sánh hiệu năng giữa các mô hình trên 1 hoặc nhiều dataset (Chương 4 & 6)."""
    df_plot = results_df.copy()
    datasets = df_plot[dataset_col].unique().tolist()

    fig, ax = plt.subplots(figsize=figsize)
    if len(datasets) > 1:
        sns.barplot(
            data=df_plot,
            x=model_col,
            y=metric,
            hue=dataset_col,
            palette="Set2",
            edgecolor="#1E293B",
            linewidth=0.7,
            ax=ax,
        )
        ax.legend(title="Bộ dữ liệu", loc="upper center", ncol=min(len(datasets), 3), frameon=True)
    else:
        sns.barplot(
            data=df_plot,
            x=model_col,
            y=metric,
            hue=model_col,
            palette="viridis",
            legend=False,
            edgecolor="#1E293B",
            linewidth=0.7,
            ax=ax,
        )

    for container in ax.containers:
        labels = [
            f"{v:.4f}" if metric in {"R2", "RMSLE", "CV R2 (mean)", "CV RMSLE (mean)"} else f"{v:,.2f}"
            for v in container.datavalues
        ]
        ax.bar_label(container, labels=labels, padding=4, fontsize=8.8, fontweight="bold")

    ax.set_xlabel("Mô hình Học máy")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=18)
    ax.set_title(title or f"Đối sánh hiệu năng các mô hình theo chỉ số {metric}")

    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max * 1.24)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    _save_and_maybe_close(fig, save_path=save_path, show=show)
    return fig, ax


def plot_cv_variance_comparison(
    cv_scores_dict,
    dataset_name="Dataset",
    metric_name="R²",
    save_path=None,
    show=False,
):
    """Trực quan hóa độ ổn định (Mean ± Std) qua 5-Fold CV để chứng minh giảm phương sai của Random Forest."""
    records = []
    for model_name, scores in cv_scores_dict.items():
        for fold_idx, val in enumerate(scores, start=1):
            records.append({"Model": model_name, "Fold": f"Fold {fold_idx}", metric_name: float(val)})
    df_cv = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Trái: Boxplot + Stripplot thể hiện độ phân tán qua 5 fold
    sns.boxplot(data=df_cv, x="Model", y=metric_name, hue="Model", palette="pastel", legend=False, width=0.5, ax=axes[0])
    sns.stripplot(data=df_cv, x="Model", y=metric_name, color="#1E293B", size=7, jitter=0.08, ax=axes[0])
    axes[0].set_title(f"Phân tán {metric_name} qua 5-Fold CV")
    axes[0].set_xlabel("Mô hình")
    axes[0].tick_params(axis="x", rotation=12)

    # Phải: Đường theo từng Fold
    for model_name, scores in cv_scores_dict.items():
        mean_v, std_v = np.mean(scores), np.std(scores)
        axes[1].plot(
            range(1, len(scores) + 1),
            scores,
            marker="o",
            linewidth=2.2,
            label=f"{model_name} (Mean={mean_v:.4f} ± {std_v:.4f})",
        )
    axes[1].set_xticks(range(1, len(next(iter(cv_scores_dict.values()))) + 1))
    axes[1].set_xticklabels([f"Fold {i}" for i in range(1, len(next(iter(cv_scores_dict.values()))) + 1)])
    axes[1].set_xlabel("Lần gập kiểm chứng chéo (CV Fold)")
    axes[1].set_ylabel(metric_name)
    axes[1].set_title(f"Độ ổn định {metric_name} trên từng Fold")
    axes[1].legend(loc="lower right", frameon=True)

    fig.suptitle(f"{dataset_name} — Phân tích Giảm phương sai (Variance Reduction)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_and_maybe_close(fig, save_path=save_path, show=show)
    return fig, axes
