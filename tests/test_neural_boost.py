"""Tests for common/pipeline.py and common/models/neural_boost.py (Tung's deliverables)."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.utils.validation import check_is_fitted

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.pipeline import (  # noqa: E402
    RANDOM_STATE,
    build_log_target_pipeline,
    build_preprocessor,
    evaluate_5fold_cv_log_target,
    get_kfold_cv,
)
from common.models.neural_boost import train_and_eval_neural_boost_models  # noqa: E402
from d1.config_d1 import CAT as D1_CAT, NUM as D1_NUM, ORD as D1_ORD, TARGET as D1_TARGET  # noqa: E402
from d2.config_d2 import CAT as D2_CAT, NUM as D2_NUM, ORD as D2_ORD, TARGET as D2_TARGET  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
REQUIRED_COLS = ["Dataset", "Model", "R2", "RMSE", "RMSLE", "MAE", "MAPE (%)", "Training Time (s)"]
MODEL_NAMES = {"MLPRegressor (Tuned)", "XGBoost (Tuned)", "LightGBM (Tuned)"}


def _toy_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.uniform(0, 10, size=n),
            "c": rng.choice(["a", "b", "c"], size=n),
            "o": rng.choice(["low", "high"], size=n),
        }
    )
    df["y"] = np.exp(1 + 0.3 * df["x1"] + 0.05 * df["x2"]) * 1000
    return df


# ---------- common/pipeline.py ----------

def test_scaled_preprocessor_standardizes_numeric():
    df = _toy_frame()
    pre = build_preprocessor(["x1", "x2"], [], scale_num=True)
    out = pre.fit_transform(df[["x1", "x2"]])
    assert np.allclose(out.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(out.std(axis=0), 1, atol=1e-2)


def test_unscaled_preprocessor_preserves_scale():
    df = _toy_frame()
    pre = build_preprocessor(["x2"], [], scale_num=False)
    out = pre.fit_transform(df[["x2"]])
    assert np.allclose(out.ravel(), df["x2"].values)


def test_ordinal_unknown_maps_to_minus_one():
    df = _toy_frame()
    pre = build_preprocessor(["x1"], [], ord_dict={"o": ["low", "high"]}, scale_num=False)
    pre.fit(df[["x1", "o"]])
    unseen = pd.DataFrame({"x1": [0.0], "o": ["medium"]})
    out = pre.transform(unseen)
    assert out[0, -1] == -1


def test_log_target_pipeline_returns_original_scale():
    df = _toy_frame()
    from sklearn.linear_model import Ridge

    model = build_log_target_pipeline(Ridge(), ["x1", "x2"], ["c"], scale_num=True)
    assert isinstance(model, TransformedTargetRegressor)
    model.fit(df[["x1", "x2", "c"]], df["y"])
    pred = model.predict(df[["x1", "x2", "c"]])
    assert np.all(np.isfinite(pred))
    assert pred.mean() > 100  # original scale, not log scale


def test_kfold_is_reproducible():
    a = list(get_kfold_cv(n_splits=5, random_state=RANDOM_STATE).split(np.arange(50)))
    b = list(get_kfold_cv(n_splits=5, random_state=RANDOM_STATE).split(np.arange(50)))
    assert len(a) == 5
    for (ta, va), (tb, vb) in zip(a, b):
        assert np.array_equal(ta, tb) and np.array_equal(va, vb)


def test_cv_helper_returns_five_finite_scores():
    from sklearn.linear_model import Ridge

    df = _toy_frame()

    def factory():
        return build_log_target_pipeline(Ridge(), ["x1", "x2"], ["c"], scale_num=True)

    cv_r2, cv_rmsle = evaluate_5fold_cv_log_target(factory, df[["x1", "x2", "c"]], df["y"])
    assert len(cv_r2) == 5 and len(cv_rmsle) == 5
    assert np.all(np.isfinite(cv_r2)) and np.all(np.isfinite(cv_rmsle))


# ---------- common/models/neural_boost.py ----------

@pytest.mark.parametrize(
    "tag, csv, num, cat, ord_, target, unit, scale",
    [
        ("d1", "d1_train.csv", D1_NUM, D1_CAT, D1_ORD, D1_TARGET, "k", 1000.0),
        ("d2", "d2_train.csv", D2_NUM, D2_CAT, D2_ORD, D2_TARGET, "Lakhs", 1.0),
    ],
)
def test_neural_boost_smoke(tag, csv, num, cat, ord_, target, unit, scale):
    path = PROCESSED / csv
    if not path.exists():
        pytest.skip(f"{path} missing")
    full = pd.read_csv(path)
    train = full.sample(min(1000, len(full)), random_state=0)
    test = full.drop(train.index).head(300)

    results, pipes = train_and_eval_neural_boost_models(
        train, test, num, cat, ord_, target, tag,
        short_tag=tag, unit_label=unit, scale_factor=scale,
        mlp_n_iter=1, boost_n_iter=1, save_plots=False,
    )

    assert set(REQUIRED_COLS).issubset(results.columns)
    assert set(results["Model"]) == MODEL_NAMES
    assert len(results) == 3
    core = results[["R2", "RMSE", "RMSLE", "MAE", "MAPE (%)"]].to_numpy(dtype=float)
    assert np.all(np.isfinite(core))
    assert set(pipes) == MODEL_NAMES
    for model in pipes.values():
        assert isinstance(model, TransformedTargetRegressor)
        check_is_fitted(model)
        pred = model.predict(test[num + cat + list(ord_)])
        assert np.all(np.isfinite(pred)) and np.all(pred > 0)
        assert hasattr(model, "feature_names_in_")


# ---------- main.py contract ----------

def test_neural_boost_plots_saved(tmp_path):
    path = PROCESSED / "d1_train.csv"
    if not path.exists():
        pytest.skip(f"{path} missing")
    full = pd.read_csv(path)
    train = full.sample(400, random_state=0)
    test = full.drop(train.index).head(200)
    train_and_eval_neural_boost_models(
        train, test, D1_NUM, D1_CAT, D1_ORD, D1_TARGET, "d1",
        short_tag="d1", unit_label="k", scale_factor=1000.0,
        figures_dir=str(tmp_path), mlp_n_iter=1, boost_n_iter=1, save_plots=True,
    )
    for name in [
        "d1_best_adv_pred_vs_actual.png",
        "d1_best_adv_residuals.png",
        "d1_xgb_feature_importance.png",
        "d1_lgbm_feature_importance.png",
        "d1_adv_cv_variance.png",
        "d1_mlp_loss_curve.png",
    ]:
        f = tmp_path / name
        assert f.exists() and f.stat().st_size > 0, name


def test_main_discovers_neural_boost_module():
    import main

    modules = main.discover_model_modules()
    names = [m["module"] if isinstance(m, dict) else str(m) for m in modules]
    joined = " ".join(names)
    assert "neural_boost" in joined
    unavailable = [m for m in modules if isinstance(m, dict) and m.get("available") is False]
    assert not any("neural_boost" in str(m) for m in unavailable)
