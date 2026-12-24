"""Leak-free scikit-learn preprocessing pipeline engine."""

from __future__ import annotations

import pickle
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from engines.data_quality_engine import is_numeric_non_bool


def _make_onehot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover - sklearn < 1.2 fallback
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _get_scaler(name: str):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    if name == "robust":
        return RobustScaler()
    if name == "none":
        return "passthrough"
    raise ValueError(f"Unsupported scaler: '{name}'.")


def _get_encoder(name: str):
    if name == "onehot":
        return _make_onehot_encoder()
    if name == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if name == "none":
        return "passthrough"
    raise ValueError(f"Unsupported encoder: '{name}'.")


def split_train_test(
    df: pd.DataFrame,
    target_col: str | None = None,
    feature_cols: Iterable[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series | None, pd.Series | None, bool]:
    """Split a DataFrame into train/test subsets while avoiding invalid stratification."""
    if not (0.05 <= test_size <= 0.5):
        raise ValueError("test_size must be between 0.05 and 0.5.")

    work_df = df.copy()
    if target_col and target_col in work_df.columns:
        work_df = work_df.dropna(subset=[target_col]).reset_index(drop=True)
        y = work_df[target_col]
        available_features = [c for c in work_df.columns if c != target_col]
    else:
        y = None
        available_features = list(work_df.columns)

    if feature_cols is not None:
        selected = [c for c in feature_cols if c in available_features]
    else:
        selected = available_features

    if not selected:
        raise ValueError("At least one feature column must be selected.")
    if len(work_df) < 10:
        raise ValueError("Dataset needs at least 10 valid rows for train/test splitting.")

    X = work_df[selected]
    stratify_used = False
    strat_arg = None

    if stratify and y is not None:
        vc = y.value_counts(dropna=True)
        if 2 <= len(vc) <= 30 and int(vc.min()) >= 2:
            test_count = max(1, int(round(len(y) * test_size)))
            if test_count >= len(vc):
                strat_arg = y
                stratify_used = True

    if y is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=strat_arg
        )
        return (
            X_train.reset_index(drop=True),
            X_test.reset_index(drop=True),
            y_train.reset_index(drop=True),
            y_test.reset_index(drop=True),
            stratify_used,
        )

    X_train, X_test = train_test_split(
        X, test_size=test_size, random_state=random_state
    )
    return X_train.reset_index(drop=True), X_test.reset_index(drop=True), None, None, False


def _prepare_categorical_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if pd.api.types.is_bool_dtype(out[col]):
            out[col] = out[col].astype("object")
        elif pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].astype("object")
    return out


def run_preprocessing_pipeline(
    df: pd.DataFrame,
    target_col: str | None = None,
    feature_cols: Iterable[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
    numeric_imputer: str = "median",
    categorical_imputer: str = "most_frequent",
    scaler: str = "standard",
    encoder: str = "onehot",
    max_onehot_cardinality: int = 30,
) -> dict[str, object]:
    """Execute a leak-free preprocessing pipeline fitted strictly on X_train."""
    X_train_raw, X_test_raw, y_train, y_test, stratify_used = split_train_test(
        df,
        target_col=target_col,
        feature_cols=feature_cols,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    dropped_cols: list[str] = []

    for col in X_train_raw.columns:
        s = X_train_raw[col]
        if s.isna().all():
            dropped_cols.append(str(col))
            continue
        if is_numeric_non_bool(s):
            numeric_cols.append(col)
        else:
            if pd.api.types.is_datetime64_any_dtype(s):
                dropped_cols.append(str(col))
                continue
            nunique = int(s.dropna().astype(str).nunique())
            if encoder == "onehot" and nunique > max_onehot_cardinality:
                dropped_cols.append(str(col))
            else:
                categorical_cols.append(col)

    if not numeric_cols and not categorical_cols:
        raise ValueError(
            "No usable features remain after filtering empty/high-cardinality columns. "
            "Try increasing max_onehot_cardinality or switching encoder to 'ordinal'."
        )

    X_train_in = _prepare_categorical_cols(
        X_train_raw[numeric_cols + categorical_cols], categorical_cols
    )
    X_test_in = _prepare_categorical_cols(
        X_test_raw[numeric_cols + categorical_cols], categorical_cols
    )

    # Ensure string consistency inside categorical columns for sklearn
    for col in categorical_cols:
        X_train_in[col] = X_train_in[col].where(
            X_train_in[col].isna(), X_train_in[col].astype(str)
        )
        X_test_in[col] = X_test_in[col].where(
            X_test_in[col].isna(), X_test_in[col].astype(str)
        )

    transformers = []
    if numeric_cols:
        num_steps = [("imputer", SimpleImputer(strategy=numeric_imputer))]
        scaler_obj = _get_scaler(scaler)
        if scaler_obj != "passthrough":
            num_steps.append(("scaler", scaler_obj))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))

    if categorical_cols:
        cat_imp_kwargs = (
            {"strategy": "constant", "fill_value": "Missing"}
            if categorical_imputer == "constant"
            else {"strategy": "most_frequent"}
        )
        cat_steps = [("imputer", SimpleImputer(**cat_imp_kwargs))]
        enc_obj = _get_encoder(encoder)
        if enc_obj != "passthrough":
            cat_steps.append(("encoder", enc_obj))
        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    # Fit strictly on X_train to guarantee zero data leakage
    X_train_arr = preprocessor.fit_transform(X_train_in)
    X_test_arr = preprocessor.transform(X_test_in)

    try:
        feature_names = [str(f) for f in preprocessor.get_feature_names_out()]
    except Exception:
        feature_names = [f"feature_{i}" for i in range(X_train_arr.shape[1])]

    X_train_processed = pd.DataFrame(X_train_arr, columns=feature_names)
    X_test_processed = pd.DataFrame(X_test_arr, columns=feature_names)

    nulls_before_train = int(X_train_in.isna().sum().sum())
    nulls_before_test = int(X_test_in.isna().sum().sum())
    nulls_after_train = int(X_train_processed.isna().sum().sum()) if encoder != "none" else 0
    nulls_after_test = int(X_test_processed.isna().sum().sum()) if encoder != "none" else 0

    before_after_nulls = pd.DataFrame(
        [
            {"Split": "Train", "NaNs Before": nulls_before_train, "NaNs After": nulls_after_train},
            {"Split": "Test", "NaNs Before": nulls_before_test, "NaNs After": nulls_after_test},
        ]
    )

    summary = {
        "leak_free": True,
        "target_col": target_col,
        "train_rows": len(X_train_processed),
        "test_rows": len(X_test_processed),
        "features_in": len(numeric_cols) + len(categorical_cols),
        "features_out": len(feature_names),
        "numeric_cols": [str(c) for c in numeric_cols],
        "categorical_cols": [str(c) for c in categorical_cols],
        "dropped_cols": dropped_cols,
        "stratified": stratify_used,
        "scaler": scaler,
        "encoder": encoder,
        "numeric_imputer": numeric_imputer,
        "categorical_imputer": categorical_imputer,
    }

    return {
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "X_train_processed": X_train_processed,
        "X_test_processed": X_test_processed,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "pipeline": preprocessor,
        "before_after_nulls": before_after_nulls,
        "summary": summary,
    }


def evaluate_baseline_model(result: dict[str, object]) -> dict[str, object]:
    """Train a lightweight baseline model to confirm processed features are ML-ready."""
    y_train = result.get("y_train")
    y_test = result.get("y_test")
    if y_train is None or y_test is None:
        return {"status": "skipped", "reason": "No target column selected (unsupervised mode)."}

    X_train = result["X_train_processed"]
    X_test = result["X_test_processed"]

    if X_train.isna().any().any() or X_test.isna().any().any():
        return {"status": "skipped", "reason": "Processed matrix contains NaNs."}
    if not all(is_numeric_non_bool(X_train[c]) for c in X_train.columns):
        return {
            "status": "skipped",
            "reason": "Select 'onehot' or 'ordinal' encoding to run a numeric baseline check.",
        }

    is_regression = is_numeric_non_bool(y_train) and y_train.nunique() > 15
    if is_regression:
        model = Ridge(alpha=1.0)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        return {
            "status": "ok",
            "task": "Regression",
            "model": "Ridge(alpha=1.0)",
            "metrics": {
                "R2": round(float(r2_score(y_test, preds)), 4),
                "MAE": round(float(mean_absolute_error(y_test, preds)), 4),
            },
        }

    y_tr_str = y_train.astype(str)
    y_te_str = y_test.astype(str)
    if y_tr_str.nunique() < 2:
        return {"status": "skipped", "reason": "Target has fewer than 2 classes in train split."}

    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_tr_str)
    preds = model.predict(X_test)
    return {
        "status": "ok",
        "task": "Classification",
        "model": "LogisticRegression(max_iter=500)",
        "metrics": {
            "Accuracy": round(float(accuracy_score(y_te_str, preds)), 4),
            "Weighted F1": round(float(f1_score(y_te_str, preds, average="weighted", zero_division=0)), 4),
        },
    }


def serialize_pipeline_pickle(pipeline: object) -> bytes:
    """Serialize a fitted scikit-learn pipeline to bytes for download."""
    return pickle.dumps(pipeline)
