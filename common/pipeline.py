"""Shared preprocessing and evaluation helpers for the advanced models.

File: common/pipeline.py
Tac gia phu trach: Tung (Advanced Models & Pipeline Lead)

Cac thanh phan chinh:
1. build_preprocessor        : ColumnTransformer (impute + scale/one-hot/ordinal).
2. build_log_target_pipeline : TransformedTargetRegressor(log1p / expm1) bao quanh Pipeline.
3. get_kfold_cv              : KFold co shuffle voi random_state co dinh.
4. evaluate_5fold_cv_log_target : 5-Fold CV tren tap train, moi fold fit lai pipeline.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from common.metrics import calculate_metrics

RANDOM_STATE = 42


def build_preprocessor(num_cols, cat_cols, ord_dict=None, scale_num=True):
    """Tao ColumnTransformer dung chung cho cac mo hinh nang cao.

    scale_num=True  : bien so duoc impute median roi chuan hoa StandardScaler (cho MLP).
    scale_num=False : bien so chi impute median, giu nguyen thang do (cho cay boosting).
    """
    transformers = []

    if num_cols:
        if scale_num:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
        else:
            num_pipe = SimpleImputer(strategy="median")
        transformers.append(("num", num_pipe, list(num_cols)))

    if cat_cols:
        transformers.append((
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            list(cat_cols),
        ))

    if ord_dict:
        ord_cols = list(ord_dict.keys())
        ord_categories = [ord_dict[c] for c in ord_cols]
        transformers.append((
            "ord",
            OrdinalEncoder(
                categories=ord_categories,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
            ord_cols,
        ))

    return ColumnTransformer(transformers=transformers)


def build_log_target_pipeline(estimator, num_cols, cat_cols, ord_dict=None, scale_num=True):
    """Boc Pipeline(preprocessor + estimator) trong TransformedTargetRegressor(log1p/expm1).

    Du doan tra ve thang do goc (USD hoac Lakhs); khong can expm1 them lan nua.
    """
    base = Pipeline([
        ("preprocessor", build_preprocessor(num_cols, cat_cols, ord_dict, scale_num=scale_num)),
        ("regressor", estimator),
    ])
    return TransformedTargetRegressor(
        regressor=base,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def get_kfold_cv(n_splits=5, random_state=RANDOM_STATE):
    """KFold co shuffle, random_state co dinh de tai lap duoc."""
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def evaluate_5fold_cv_log_target(pipeline_factory, X_train, y_train, n_splits=5,
                                 random_state=RANDOM_STATE):
    """Danh gia 5-Fold CV: moi fold tao pipeline moi, fit tren fold train, do tren fold val.

    pipeline_factory: callable tra ve TransformedTargetRegressor chua fit.
    Tra ve (cv_r2_scores, cv_rmsle_scores) tren thang do goc.
    """
    cv_r2, cv_rmsle = [], []
    for tr_idx, val_idx in get_kfold_cv(n_splits, random_state).split(X_train):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        pipe = pipeline_factory()
        pipe.fit(X_tr, y_tr)
        y_val_pred = pipe.predict(X_val)

        metrics = calculate_metrics(y_val, y_val_pred)
        cv_r2.append(metrics["R2"])
        cv_rmsle.append(metrics["RMSLE"])

    return cv_r2, cv_rmsle
