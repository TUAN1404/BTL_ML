"""Kiểm thử đơn vị cho mô-đun đồ thị common/plots.py và mô hình cây common/models/trees.py.
File: tests/test_plots_and_trees.py
"""

import os
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from common.plots import (
    aggregate_feature_importances,
    clean_feature_name,
    plot_cv_variance_comparison,
    plot_feature_importance,
    plot_model_comparison,
    plot_overfitting_curve,
    plot_predicted_vs_actual,
    plot_residuals,
    plot_shallow_tree,
)
from common.models.trees import build_tree_preprocessor
from d1.config_d1 import CAT as CAT_D1, NUM as NUM_D1, ORD as ORD_D1, TARGET as TARGET_D1
from d2.config_d2 import CAT as CAT_D2, NUM as NUM_D2, ORD as ORD_D2, TARGET as TARGET_D2


def test_clean_and_aggregate_feature_importances():
    assert clean_feature_name("num__sqft_living") == "sqft_living"
    assert clean_feature_name("cat__zipcode_98004") == "zipcode_98004"
    assert clean_feature_name("ord__Locality_Type") == "Locality_Type"

    names = ["num__sqft_living", "cat__zipcode_98004", "cat__zipcode_98112", "ord__Locality_Type"]
    imps = [0.50, 0.20, 0.15, 0.15]
    agg = aggregate_feature_importances(names, imps)

    assert set(agg["Feature"]) == {"sqft_living", "zipcode", "Locality_Type"}
    zip_imp = agg.loc[agg["Feature"] == "zipcode", "Importance"].iloc[0]
    assert np.isclose(zip_imp, 0.35)


def test_all_plotting_functions_export_png(tmp_path):
    rng = np.random.default_rng(42)
    y_true = rng.uniform(100_000, 900_000, size=120)
    y_pred = y_true * rng.normal(1.0, 0.12, size=120)

    p1 = tmp_path / "pred_actual.png"
    plot_predicted_vs_actual(y_true, y_pred, "RF", "King County", unit="Nghìn USD", scale_factor=1000.0, save_path=str(p1))
    assert p1.exists() and p1.stat().st_size > 0

    p2 = tmp_path / "residuals.png"
    plot_residuals(y_true, y_pred, "RF", "King County", use_log_residual=True, save_path=str(p2))
    assert p2.exists() and p2.stat().st_size > 0

    p3 = tmp_path / "overfit.png"
    plot_overfitting_curve(
        depths=[2, 4, 8, 12, None],
        train_scores=[0.60, 0.72, 0.85, 0.94, 0.999],
        cv_scores=[0.58, 0.69, 0.78, 0.76, 0.71],
        test_scores=[0.59, 0.70, 0.79, 0.77, 0.72],
        best_depth=8,
        dataset_name="King County",
        save_path=str(p3),
    )
    assert p3.exists() and p3.stat().st_size > 0

    X_dummy = rng.normal(size=(120, 4))
    dt = DecisionTreeRegressor(max_depth=3, random_state=42).fit(X_dummy, np.log1p(y_true))
    p4 = tmp_path / "shallow_tree.png"
    plot_shallow_tree(dt, ["num__sqft_living", "num__grade", "num__lat", "cat__zipcode_98004"], save_path=str(p4))
    assert p4.exists() and p4.stat().st_size > 0

    p5 = tmp_path / "feat_imp.png"
    plot_feature_importance(
        ["num__sqft_living", "num__grade", "cat__zipcode_98004", "cat__zipcode_98112"],
        [0.45, 0.30, 0.15, 0.10],
        top_n=4,
        save_path=str(p5),
    )
    assert p5.exists() and p5.stat().st_size > 0

    p6 = tmp_path / "comparison.png"
    df_cmp = pd.DataFrame([
        {"Dataset": "King County", "Model": "Ridge", "R2": 0.8717},
        {"Dataset": "King County", "Model": "Random Forest", "R2": 0.8850},
        {"Dataset": "Indian Urban", "Model": "Ridge", "R2": 0.7261},
        {"Dataset": "Indian Urban", "Model": "Random Forest", "R2": 0.8200},
    ])
    plot_model_comparison(df_cmp, metric="R2", save_path=str(p6))
    assert p6.exists() and p6.stat().st_size > 0

    p7 = tmp_path / "variance.png"
    plot_cv_variance_comparison(
        {"Decision Tree": [0.74, 0.78, 0.72, 0.77, 0.75], "Random Forest": [0.86, 0.87, 0.865, 0.868, 0.862]},
        dataset_name="King County",
        save_path=str(p7),
    )
    assert p7.exists() and p7.stat().st_size > 0


def test_tree_preprocessor_works_on_both_datasets():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d1 = pd.read_csv(os.path.join(base_dir, "data", "processed", "d1_train.csv"), nrows=200)
    d2 = pd.read_csv(os.path.join(base_dir, "data", "processed", "d2_train.csv"), nrows=200)

    prep1 = build_tree_preprocessor(NUM_D1, CAT_D1, ORD_D1)
    X1 = prep1.fit_transform(d1[NUM_D1 + CAT_D1])
    assert X1.shape[0] == 200 and not np.isnan(X1).any()

    prep2 = build_tree_preprocessor(NUM_D2, CAT_D2, ORD_D2)
    X2 = prep2.fit_transform(d2[NUM_D2 + CAT_D2 + list(ORD_D2.keys())])
    assert X2.shape[0] == 200 and not np.isnan(X2).any()
