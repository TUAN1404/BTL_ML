"""Mo hinh nang cao: MLPRegressor, XGBoost, LightGBM (tuned) tren d1 va d2.

File: common/models/neural_boost.py
Tac gia phu trach: Tung (Advanced Models & Pipeline Lead)

Moi mo hinh duoc boc trong TransformedTargetRegressor(log1p/expm1) qua
common/pipeline.py. Tuning bang RandomizedSearchCV (5-Fold, RMSLE).
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.utils.validation import check_is_fitted

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from xgboost import XGBRegressor  # noqa: E402
from lightgbm import LGBMRegressor, early_stopping  # noqa: E402

from common.metrics import calculate_metrics, print_metrics_table  # noqa: E402
from common.pipeline import (  # noqa: E402
    RANDOM_STATE,
    build_log_target_pipeline,
    build_preprocessor,
    evaluate_5fold_cv_log_target,
    get_kfold_cv,
)
from common.plots import (  # noqa: E402
    aggregate_feature_importances,
    plot_cv_variance_comparison,
    plot_feature_importance,
    plot_predicted_vs_actual,
    plot_residuals,
)
from d1.config_d1 import CAT as CAT_D1, NUM as NUM_D1, ORD as ORD_D1, TARGET as TARGET_D1  # noqa: E402
from d2.config_d2 import CAT as CAT_D2, NUM as NUM_D2, ORD as ORD_D2, TARGET as TARGET_D2  # noqa: E402

warnings.filterwarnings("ignore")

RESULTS_DIR = os.path.join(ROOT_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

MLP_NAME = "MLPRegressor (Tuned)"
XGB_NAME = "XGBoost (Tuned)"
LGBM_NAME = "LightGBM (Tuned)"


def _feature_cols(num_cols, cat_cols, ord_dict):
    return list(num_cols) + list(cat_cols) + (list(ord_dict.keys()) if ord_dict else [])


def _clean_params(params):
    """Chuyen numpy scalar thanh kieu Python de json.dumps duoc."""
    out = {}
    for k, v in params.items():
        out[k] = v.item() if isinstance(v, np.generic) else v
    return out


def _batch_sizes(n_rows):
    return [bs for bs in (64, 128, 256) if bs <= max(64, int(n_rows * 0.7))]


def _tune(estimator_factory, scale_num, param_dist, n_iter, X, y_log, num_cols, cat_cols, ord_dict):
    """RandomizedSearchCV tren Pipeline(preprocessor + estimator) voi target da log1p."""
    inner = build_log_target_pipeline(
        estimator_factory(), num_cols, cat_cols, ord_dict, scale_num=scale_num
    ).regressor  # Pipeline ben trong, tranh log-transform 2 lan
    search = RandomizedSearchCV(
        estimator=inner,
        param_distributions={f"regressor__{k}": v for k, v in param_dist.items()},
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=get_kfold_cv(n_splits=5),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y_log)
    best = _clean_params(search.best_params_)
    best = {k.replace("regressor__", "", 1): v for k, v in best.items()}
    return best


def _early_stop_xgb(best_params, X, y_log, num_cols, cat_cols, ord_dict):
    """Chan doan early stopping cho XGBoost tren split 90/10 cua tap train."""
    X_tr, X_val, y_tr, y_val = train_test_split(X, y_log, test_size=0.1, random_state=RANDOM_STATE)
    pre = build_preprocessor(num_cols, cat_cols, ord_dict, scale_num=False)
    X_tr_t = pre.fit_transform(X_tr)
    X_val_t = pre.transform(X_val)
    model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=0,
        early_stopping_rounds=50,
        eval_metric="rmse",
        **{**best_params, "n_estimators": 1500},
    )
    model.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], verbose=False)
    best_rmse = float(model.best_score)
    return {"best_iteration": int(model.best_iteration), "best_val_rmsle": round(best_rmse, 6)}


def _early_stop_lgbm(best_params, X, y_log, num_cols, cat_cols, ord_dict):
    """Chan doan early stopping cho LightGBM tren split 90/10 cua tap train."""
    X_tr, X_val, y_tr, y_val = train_test_split(X, y_log, test_size=0.1, random_state=RANDOM_STATE)
    pre = build_preprocessor(num_cols, cat_cols, ord_dict, scale_num=False)
    X_tr_t = pre.fit_transform(X_tr)
    X_val_t = pre.transform(X_val)
    model = LGBMRegressor(
        objective="regression",
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=-1,
        **{**best_params, "n_estimators": 1500},
    )
    model.fit(
        X_tr_t, y_tr,
        eval_set=[(X_val_t, y_val)],
        eval_metric="rmse",
        callbacks=[early_stopping(50, verbose=False)],
    )
    best_iter = int(model.best_iteration_)
    best_rmse = float(model.best_score_["valid_0"]["rmse"])
    return {"best_iteration": best_iter, "best_val_rmsle": round(best_rmse, 6)}


def _gain_importances(pipe, is_lgbm):
    """Trich feature importance (gain, chuan hoa tong = 1) cho XGBoost hoac LightGBM."""
    reg_pipe = pipe.regressor_
    pre = reg_pipe.named_steps["preprocessor"]
    model = reg_pipe.named_steps["regressor"]
    feature_names = pre.get_feature_names_out()
    if is_lgbm:
        raw = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=float)
    else:
        raw = np.asarray(model.feature_importances_, dtype=float)
    total = raw.sum()
    if total <= 0:
        raw = np.asarray(model.feature_importances_, dtype=float)
        total = raw.sum()
    importances = raw / total if total > 0 else raw
    return list(feature_names), importances


def plot_mlp_loss_curve(mlp_pipe, dataset_name, save_path=None):
    """Ve duong cong loss (train) va validation R2 theo epoch cua MLP sau khi fit."""
    import matplotlib.pyplot as plt

    mlp = mlp_pipe.regressor_.named_steps["regressor"]
    loss_curve = list(getattr(mlp, "loss_curve_", []))
    val_scores = list(getattr(mlp, "validation_scores_", []) or [])
    epochs = np.arange(1, len(loss_curve) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    l1, = ax.plot(epochs, loss_curve, color="tab:blue", label="Train loss (MSE, log1p)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train loss (MSE)", color="tab:blue")
    lines = [l1]
    if val_scores:
        ax2 = ax.twinx()
        val_epochs = np.arange(1, len(val_scores) + 1)
        l2, = ax2.plot(val_epochs, val_scores, color="tab:orange", label="Validation R2 (log1p)")
        ax2.set_ylabel("Validation R2", color="tab:orange")
        best_epoch = int(np.argmax(val_scores)) + 1
        ax2.axvline(best_epoch, color="gray", linestyle="--")
        ax2.annotate(f"best epoch {best_epoch}: R2={max(val_scores):.4f}",
                     xy=(best_epoch, max(val_scores)), xytext=(10, -20),
                     textcoords="offset points")
        lines.append(l2)
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right")
    ax.grid(alpha=0.3)
    ax.set_title(f"MLP Loss Curve & Early Stopping - {dataset_name}")
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _mlp_convergence(pipe):
    """Thong ke hoi tu cua MLP da fit (do duoc, khong noi suy)."""
    mlp = pipe.regressor_.named_steps["regressor"]
    out = {
        "n_iter": int(mlp.n_iter_),
        "final_loss": round(float(mlp.loss_curve_[-1]), 6),
        "best_loss": round(float(min(mlp.loss_curve_)), 6),
    }
    vs = getattr(mlp, "validation_scores_", None)
    if vs:
        out["best_val_r2"] = round(float(max(vs)), 6)
        out["best_val_epoch"] = int(np.argmax(vs)) + 1
    return out


def _dataset_tag(dataset_name, short_tag):
    if short_tag:
        return short_tag
    return "d1" if "king county" in dataset_name.lower() else "d2"


def _train_and_eval_dataset_details(
    df_train,
    df_test,
    num_cols,
    cat_cols,
    ord_dict,
    target_col,
    dataset_name,
    short_tag=None,
    unit_label="",
    scale_factor=1.0,
    figures_dir=None,
    mlp_n_iter=6,
    boost_n_iter=12,
    save_plots=True,
):
    """Huan luyen, danh gia va tra ve chi tiet (results, pipelines, importances, meta)."""
    feature_cols = _feature_cols(num_cols, cat_cols, ord_dict)
    X_train = df_train[feature_cols]
    y_train = df_train[target_col]
    X_test = df_test[feature_cols]
    y_test = df_test[target_col]
    y_train_log = np.log1p(y_train)
    test_name = f"{dataset_name} (Test)"
    tag = _dataset_tag(dataset_name, short_tag)

    specs = [
        (MLP_NAME, lambda: MLPRegressor(
            activation="relu", solver="adam", early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=15, max_iter=300,
            random_state=RANDOM_STATE,
        ), True, {
            "hidden_layer_sizes": [(64, 32), (128, 64), (128, 64, 32), (256, 128)],
            "alpha": [1e-4, 1e-3, 1e-2, 1e-1],
            "learning_rate_init": [5e-4, 1e-3, 3e-3, 5e-3],
            "batch_size": _batch_sizes(len(df_train)),
        }, mlp_n_iter),
        (XGB_NAME, lambda: XGBRegressor(
            objective="reg:squarederror", tree_method="hist",
            random_state=RANDOM_STATE, n_jobs=1, verbosity=0,
        ), False, {
            "n_estimators": [200, 400, 600, 800],
            "max_depth": [4, 5, 6, 8],
            "learning_rate": [0.03, 0.05, 0.08, 0.1],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
            "reg_alpha": [0.0, 0.1, 1.0],
            "reg_lambda": [1.0, 2.0, 5.0],
            "min_child_weight": [1, 3, 5, 10],
        }, boost_n_iter),
        (LGBM_NAME, lambda: LGBMRegressor(
            objective="regression", random_state=RANDOM_STATE, n_jobs=1, verbosity=-1,
        ), False, {
            "n_estimators": [200, 400, 600, 800],
            "num_leaves": [15, 31, 63, 95],
            "max_depth": [-1, 6, 8, 12],
            "learning_rate": [0.03, 0.05, 0.08, 0.1],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "subsample_freq": [1],
            "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
            "min_child_samples": [10, 20, 30, 50],
            "reg_alpha": [0.0, 0.1, 1.0],
            "reg_lambda": [0.0, 1.0, 5.0],
        }, boost_n_iter),
    ]

    rows, pipelines, meta_models = [], {}, {}
    importance_frames = []
    for model_name, est_factory, scale_num, grid, n_iter in specs:
        t0 = time.time()
        best_params = _tune(est_factory, scale_num, grid, n_iter, X_train, y_train_log,
                            num_cols, cat_cols, ord_dict)
        tune_time = time.time() - t0

        if model_name == XGB_NAME:
            meta_models[model_name] = {
                "best_params": best_params,
                "tuning_time_s": round(tune_time, 2),
                "early_stopping": _early_stop_xgb(best_params, X_train, y_train_log,
                                                  num_cols, cat_cols, ord_dict),
            }
        elif model_name == LGBM_NAME:
            meta_models[model_name] = {
                "best_params": best_params,
                "tuning_time_s": round(tune_time, 2),
                "early_stopping": _early_stop_lgbm(best_params, X_train, y_train_log,
                                                   num_cols, cat_cols, ord_dict),
            }
        else:
            meta_models[model_name] = {
                "best_params": best_params,
                "tuning_time_s": round(tune_time, 2),
            }

        # Estimator cuoi cung, dung best params, n_jobs phuc vu huan luyen don
        if model_name == MLP_NAME:
            final_est = MLPRegressor(
                activation="relu", solver="adam", early_stopping=True,
                validation_fraction=0.1, n_iter_no_change=15, max_iter=300,
                random_state=RANDOM_STATE, **best_params,
            )
        elif model_name == XGB_NAME:
            final_est = XGBRegressor(
                objective="reg:squarederror", tree_method="hist",
                random_state=RANDOM_STATE, n_jobs=1, verbosity=0, **best_params,
            )
        else:
            final_est = LGBMRegressor(
                objective="regression", random_state=RANDOM_STATE, n_jobs=1,
                verbosity=-1, **best_params,
            )

        pipe = build_log_target_pipeline(final_est, num_cols, cat_cols, ord_dict, scale_num=scale_num)
        t1 = time.time()
        pipe.fit(X_train, y_train)
        fit_time = round(time.time() - t1, 2)

        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)
        if model_name == MLP_NAME:
            meta_models[model_name]["convergence"] = _mlp_convergence(pipe)
        train_r2 = float(calculate_metrics(y_train, train_pred, model_name, "Train")["R2"])
        test_m = calculate_metrics(y_test, test_pred, model_name, test_name)

        def factory(est_factory=est_factory, scale_num=scale_num, best_params=best_params):
            base = est_factory()
            base.set_params(**best_params)
            return build_log_target_pipeline(base, num_cols, cat_cols, ord_dict, scale_num=scale_num)

        cv_r2, cv_rmsle = evaluate_5fold_cv_log_target(factory, X_train, y_train)

        rows.append({
            "Dataset": test_name,
            "Model": model_name,
            "R2": test_m["R2"],
            "RMSE": test_m["RMSE"],
            "RMSLE": test_m["RMSLE"],
            "MAE": test_m["MAE"],
            "MAPE (%)": test_m["MAPE (%)"],
            "Training Time (s)": fit_time,
            "CV R2 (mean)": round(float(np.mean(cv_r2)), 4),
            "CV RMSLE (mean)": round(float(np.mean(cv_rmsle)), 4),
            "Best Alpha": np.nan,
            "Train R2": round(train_r2, 4),
            "CV R2 (std)": round(float(np.std(cv_r2)), 4),
            "CV RMSLE (std)": round(float(np.std(cv_rmsle)), 4),
            "Best Params": json.dumps(best_params, ensure_ascii=False, default=str),
            "_cv_r2": cv_r2,
        })
        pipelines[model_name] = pipe

        if model_name in (XGB_NAME, LGBM_NAME):
            feat, imp = _gain_importances(pipe, is_lgbm=(model_name == LGBM_NAME))
            agg = aggregate_feature_importances(feat, imp)
            agg.insert(0, "Model", model_name)
            importance_frames.append(agg)

    results_df = pd.DataFrame(rows)
    cv_r2_map = {r["Model"]: r.pop("_cv_r2") for r in rows}
    results_df = pd.DataFrame(rows)

    # Mo hinh nang cao co RMSLE thu nghiem thap nhat (tren tap Test) cho bieu do chan doan
    best_name = str(results_df.sort_values("RMSLE").iloc[0]["Model"])
    best_pipe = pipelines[best_name]
    if save_plots and figures_dir:
        os.makedirs(figures_dir, exist_ok=True)
        y_best = best_pipe.predict(X_test)
        plot_predicted_vs_actual(
            y_test, y_best, model_name=best_name, dataset_name=dataset_name,
            unit=unit_label, scale_factor=scale_factor,
            save_path=os.path.join(figures_dir, f"{tag}_best_adv_pred_vs_actual.png"),
        )
        plot_residuals(
            y_test, y_best, model_name=best_name, dataset_name=dataset_name,
            unit=unit_label, scale_factor=scale_factor, use_log_residual=True,
            save_path=os.path.join(figures_dir, f"{tag}_best_adv_residuals.png"),
        )
        for model_name, suffix in ((XGB_NAME, "xgb"), (LGBM_NAME, "lgbm")):
            feat, imp = _gain_importances(pipelines[model_name], is_lgbm=(suffix == "lgbm"))
            plot_feature_importance(
                feat, imp, top_n=15, dataset_name=dataset_name, model_name=model_name,
                aggregate_categorical=True,
                save_path=os.path.join(figures_dir, f"{tag}_{suffix}_feature_importance.png"),
            )
        plot_cv_variance_comparison(
            cv_r2_map, dataset_name=dataset_name, metric_name="R2",
            save_path=os.path.join(figures_dir, f"{tag}_adv_cv_variance.png"),
        )
        plot_mlp_loss_curve(
            pipelines[MLP_NAME], dataset_name=dataset_name,
            save_path=os.path.join(figures_dir, f"{tag}_mlp_loss_curve.png"),
        )

    imp_df = (pd.concat(importance_frames, ignore_index=True)
              if importance_frames else pd.DataFrame(columns=["Model", "Feature", "Importance"]))
    return results_df, pipelines, imp_df, meta_models


def train_and_eval_neural_boost_models(
    df_train,
    df_test,
    num_cols,
    cat_cols,
    ord_dict,
    target_col,
    dataset_name,
    short_tag=None,
    unit_label="",
    scale_factor=1.0,
    figures_dir=None,
    mlp_n_iter=6,
    boost_n_iter=12,
    save_plots=True,
):
    """Entry point cho main.py: tra ve (results_df, trained_pipelines)."""
    results_df, pipelines, _, _ = _train_and_eval_dataset_details(
        df_train, df_test, num_cols, cat_cols, ord_dict, target_col, dataset_name,
        short_tag=short_tag, unit_label=unit_label, scale_factor=scale_factor,
        figures_dir=figures_dir, mlp_n_iter=mlp_n_iter, boost_n_iter=boost_n_iter,
        save_plots=save_plots,
    )
    return results_df, pipelines


def _run_dataset_neural_boost(name, spec, tag, save_outputs):
    df_train = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", f"{tag}_train.csv"))
    df_test = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", f"{tag}_test.csv"))
    results_df, _, imp_df, meta = _train_and_eval_dataset_details(
        df_train, df_test, spec["num_cols"], spec["cat_cols"], spec["ord_dict"],
        spec["target"], name, short_tag=tag, unit_label=spec["unit"],
        scale_factor=spec["scale"], figures_dir=FIGURES_DIR, save_plots=save_outputs,
    )
    imp_df.insert(0, "Dataset", f"{name} (Test)")
    print_metrics_table(results_df.drop(columns=["Best Params"]).to_dict("records"),
                        title=f"NEURAL / BOOST - {name}")
    return results_df, imp_df, meta


def run_all_neural_boost_experiments(save_outputs=True):
    """Chay d1 va d2, luu CSV va JSON tong hop."""
    specs = {
        "d1": {"name": "King County (USD)", "num_cols": NUM_D1, "cat_cols": CAT_D1,
               "ord_dict": ORD_D1, "target": TARGET_D1, "unit": "Nghìn USD", "scale": 1000.0},
        "d2": {"name": "Indian Urban (Lakhs)", "num_cols": NUM_D2, "cat_cols": CAT_D2,
               "ord_dict": ORD_D2, "target": TARGET_D2, "unit": "Lakhs INR", "scale": 1.0},
    }
    all_results, all_imps, summary = [], [], {}
    for tag, spec in specs.items():
        res, imp, meta = _run_dataset_neural_boost(spec["name"], spec, tag, save_outputs)
        all_results.append(res)
        all_imps.append(imp)
        summary[tag] = meta

    results_df = pd.concat(all_results, ignore_index=True)
    imp_all = pd.concat(all_imps, ignore_index=True)
    if save_outputs:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        results_df.to_csv(os.path.join(RESULTS_DIR, "neural_boost_results.csv"), index=False)
        imp_all.to_csv(os.path.join(RESULTS_DIR, "neural_boost_feature_importances.csv"), index=False)
        with open(os.path.join(RESULTS_DIR, "neural_boost_experiments_summary.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False, default=str)
    return results_df, imp_all, summary


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_all_neural_boost_experiments()
