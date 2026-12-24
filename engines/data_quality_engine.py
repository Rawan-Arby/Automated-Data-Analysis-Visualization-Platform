"""Dataset-independent data quality auditing, hashing, and safe cleaning engine."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

import numpy as np
import pandas as pd

HIDDEN_MISSING_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "na",
        "n/a",
        "n/d",
        "nan",
        "null",
        "none",
        "nil",
        "missing",
        "unknown",
        "prefer not to say",
        "prefer not to answer",
        "not specified",
        "not provided",
        "unspecified",
        "-",
        "--",
        "?",
    }
)


def is_text_like(series: pd.Series) -> bool:
    """Return True for object, string, or categorical series."""
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def is_numeric_non_bool(series: pd.Series) -> bool:
    """Return True for numeric columns excluding booleans."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
        series
    )


def compute_sha256(raw_bytes: bytes) -> str:
    """Return the SHA-256 hex digest for raw file bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_file_hashes(raw_bytes: bytes) -> dict[str, object]:
    """Compute SHA-256, SHA-1, MD5 digests and byte size for uploaded file bytes."""
    return {
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "sha1": hashlib.sha1(raw_bytes).hexdigest(),
        "md5": hashlib.md5(raw_bytes).hexdigest(),
        "size_bytes": len(raw_bytes),
    }


def count_hidden_missing(series: pd.Series) -> int:
    """Count non-null text cells that match common hidden missing placeholders."""
    if not is_text_like(series):
        return 0
    cleaned = series.dropna().astype(str).str.strip().str.lower()
    return int(cleaned.isin(HIDDEN_MISSING_TOKENS).sum())


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> dict[str, object]:
    """Detect numeric outliers using the Tukey IQR fence rule."""
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 4:
        return {
            "count": 0,
            "pct": 0.0,
            "lower_bound": None,
            "upper_bound": None,
            "q1": None,
            "q3": None,
            "iqr": None,
            "indices": [],
        }

    q1 = float(numeric.quantile(0.25))
    q3 = float(numeric.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    mask = (numeric < lower) | (numeric > upper)
    outlier_idx = numeric.index[mask].tolist()

    return {
        "count": int(mask.sum()),
        "pct": round(100.0 * float(mask.sum()) / len(numeric), 2),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "indices": outlier_idx,
    }


def detect_outliers_zscore(
    series: pd.Series, threshold: float = 3.0
) -> dict[str, object]:
    """Detect numeric outliers using standard Z-score thresholding."""
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 4:
        return {"count": 0, "pct": 0.0, "threshold": threshold, "indices": []}

    std = float(numeric.std(ddof=1))
    if std == 0.0 or np.isnan(std):
        return {"count": 0, "pct": 0.0, "threshold": threshold, "indices": []}

    z_scores = (numeric - float(numeric.mean())).abs() / std
    mask = z_scores > threshold
    return {
        "count": int(mask.sum()),
        "pct": round(100.0 * float(mask.sum()) / len(numeric), 2),
        "threshold": threshold,
        "indices": numeric.index[mask].tolist(),
    }


def detect_multi_value_columns(
    df: pd.DataFrame, sep: str = ";", min_ratio: float = 0.05
) -> list[dict[str, object]]:
    """Detect text columns containing delimiter-separated multi-select values."""
    detected: list[dict[str, object]] = []
    for col in df.columns:
        s = df[col]
        if not is_text_like(s):
            continue
        non_null = s.dropna().astype(str).str.strip()
        non_null = non_null[~non_null.str.lower().isin(HIDDEN_MISSING_TOKENS)]
        if len(non_null) == 0:
            continue

        contains_sep = non_null.str.contains(re.escape(sep), regex=True)
        ratio = float(contains_sep.mean())
        if ratio >= min_ratio:
            tokens = (
                non_null.str.split(sep)
                .explode()
                .str.strip()
            )
            tokens = tokens[
                (tokens != "") & (~tokens.str.lower().isin(HIDDEN_MISSING_TOKENS))
            ]
            top_items = tokens.value_counts().head(5).index.tolist()
            avg_items = round(
                float(
                    non_null.str.split(sep)
                    .apply(
                        lambda lst: sum(
                            1
                            for item in lst
                            if item.strip()
                            and item.strip().lower() not in HIDDEN_MISSING_TOKENS
                        )
                    )
                    .mean()
                ),
                2,
            )
            detected.append(
                {
                    "column": str(col),
                    "delimiter": sep,
                    "multi_value_row_pct": round(100.0 * ratio, 2),
                    "unique_tokens": int(tokens.nunique()),
                    "avg_items_per_row": avg_items,
                    "sample_top_items": top_items,
                }
            )
    return detected


def _safe_duplicate_count(df: pd.DataFrame) -> int:
    try:
        return int(df.duplicated().sum())
    except TypeError:
        return int(df.astype(str).duplicated().sum())


def audit_dataframe(df: pd.DataFrame, sep: str = ";") -> dict[str, object]:
    """Compute dataset-wide quality metrics and per-column audit summary."""
    n_rows, n_cols = df.shape
    total_cells = max(n_rows * n_cols, 1)
    dup_rows = _safe_duplicate_count(df)
    mem_kb = round(float(df.memory_usage(deep=True).sum()) / 1024.0, 2)

    column_rows: list[dict[str, object]] = []
    total_nulls = 0
    total_hidden = 0
    total_outliers = 0

    for col in df.columns:
        s = df[col]
        null_cnt = int(s.isna().sum())
        hidden_cnt = count_hidden_missing(s)
        total_nulls += null_cnt
        total_hidden += hidden_cnt

        try:
            unique_cnt = int(s.nunique(dropna=True))
        except TypeError:
            unique_cnt = int(s.dropna().astype(str).nunique())

        outlier_cnt = 0
        if is_numeric_non_bool(s):
            outlier_cnt = int(detect_outliers_iqr(s)["count"])
            total_outliers += outlier_cnt

        column_rows.append(
            {
                "Column": str(col),
                "Dtype": str(s.dtype),
                "Missing (NaN)": null_cnt,
                "Hidden Missing": hidden_cnt,
                "Missing %": round(100.0 * (null_cnt + hidden_cnt) / max(n_rows, 1), 2),
                "Unique Values": unique_cnt,
                "IQR Outliers": outlier_cnt,
            }
        )

    missing_ratio = (total_nulls + total_hidden) / total_cells
    dup_ratio = dup_rows / max(n_rows, 1)
    completeness_pct = round(100.0 * (1.0 - missing_ratio), 2)
    quality_score = round(
        max(0.0, min(100.0, 100.0 * (1.0 - 0.65 * missing_ratio - 0.35 * dup_ratio))),
        2,
    )

    multi_value_cols = detect_multi_value_columns(df, sep=sep) if n_rows > 0 else []

    return {
        "rows": n_rows,
        "columns": n_cols,
        "total_nulls": total_nulls,
        "total_hidden_missing": total_hidden,
        "total_missing_effective": total_nulls + total_hidden,
        "missing_pct": round(100.0 * missing_ratio, 2),
        "completeness_pct": completeness_pct,
        "duplicate_rows": dup_rows,
        "total_iqr_outliers": total_outliers,
        "memory_kb": mem_kb,
        "quality_score": quality_score,
        "multi_value_columns": multi_value_cols,
        "column_report": pd.DataFrame(column_rows),
    }


def trim_text_whitespace(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Strip leading/trailing whitespace and collapse repeated internal spaces."""
    out = df.copy()
    changed_cells = 0
    for col in out.columns:
        if is_text_like(out[col]):
            series = out[col].astype("object")
            mask = series.notna()
            if not mask.any():
                continue
            original = series.loc[mask].astype(str)
            cleaned = original.str.strip().str.replace(r"\s+", " ", regex=True)
            diff_count = int((original != cleaned).sum())
            if diff_count > 0:
                series.loc[mask] = cleaned
                out[col] = series
                changed_cells += diff_count
    return out, f"Trimmed and normalized whitespace across {changed_cells} text cell(s)."


def normalize_hidden_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Replace hidden missing placeholder strings with standard NaN values."""
    out = df.copy()
    replaced = 0
    for col in out.columns:
        if is_text_like(out[col]):
            series = out[col].astype("object")
            mask = series.notna()
            if not mask.any():
                continue
            lowered = series.loc[mask].astype(str).str.strip().str.lower()
            is_hidden = lowered.isin(HIDDEN_MISSING_TOKENS)
            count = int(is_hidden.sum())
            if count > 0:
                hidden_indices = is_hidden[is_hidden].index
                series.loc[hidden_indices] = np.nan
                out[col] = series
                replaced += count
    return out, f"Converted {replaced} hidden missing token(s) to NaN."


def standardize_text_casing(
    df: pd.DataFrame, columns: Iterable[str] | None = None, mode: str = "title"
) -> tuple[pd.DataFrame, str]:
    """Standardize casing ('title', 'lower', 'upper') for selected text columns."""
    if mode not in {"title", "lower", "upper"}:
        raise ValueError("mode must be one of: 'title', 'lower', 'upper'.")

    out = df.copy()
    target_cols = list(columns) if columns is not None else [c for c in out.columns if is_text_like(out[c])]
    changed_cells = 0

    for col in target_cols:
        if col not in out.columns or not is_text_like(out[col]):
            continue
        series = out[col].astype("object")
        mask = series.notna()
        if not mask.any():
            continue
        original = series.loc[mask].astype(str)
        if mode == "title":
            transformed = original.str.title()
        elif mode == "lower":
            transformed = original.str.lower()
        else:
            transformed = original.str.upper()

        diff_count = int((original != transformed).sum())
        if diff_count > 0:
            series.loc[mask] = transformed
            out[col] = series
            changed_cells += diff_count

    return out, f"Standardized text casing ({mode}) across {changed_cells} cell(s)."


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Remove exact duplicate rows and reset the DataFrame index."""
    before = len(df)
    try:
        out = df.drop_duplicates().reset_index(drop=True)
    except TypeError:
        keep_mask = ~df.astype(str).duplicated()
        out = df.loc[keep_mask].reset_index(drop=True)
    removed = before - len(out)
    return out, f"Removed {removed} exact duplicate row(s)."


def drop_columns(df: pd.DataFrame, columns: Iterable[str]) -> tuple[pd.DataFrame, str]:
    """Drop specified columns safely if present."""
    to_drop = [c for c in columns if c in df.columns]
    if not to_drop:
        return df.copy(), "No matching columns selected to drop."
    out = df.drop(columns=to_drop)
    return out, f"Dropped {len(to_drop)} column(s): {', '.join(map(str, to_drop))}."


def impute_column_missing(
    df: pd.DataFrame,
    column: str,
    strategy: str = "median",
    fill_value: object = None,
) -> tuple[pd.DataFrame, str]:
    """Handle missing values in a single column using a chosen strategy."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found.")

    out = df.copy()
    before_nulls = int(out[column].isna().sum())
    if before_nulls == 0:
        return out, f"Column '{column}' had no missing (NaN) values to impute."

    if strategy == "drop_rows":
        out = out.dropna(subset=[column]).reset_index(drop=True)
        return out, f"Dropped {before_nulls} row(s) with missing values in '{column}'."

    if strategy in {"mean", "median"}:
        if not is_numeric_non_bool(out[column]):
            raise ValueError(
                f"Strategy '{strategy}' requires a numeric column ('{column}' is {out[column].dtype})."
            )
        value = float(out[column].mean()) if strategy == "mean" else float(out[column].median())
        out[column] = out[column].fillna(value)
        return out, f"Imputed {before_nulls} missing value(s) in '{column}' using {strategy} ({value:.4g})."

    if strategy == "mode":
        modes = out[column].mode(dropna=True)
        if modes.empty:
            return out, f"Could not compute mode for '{column}' (all values are missing)."
        value = modes.iloc[0]
        out[column] = out[column].fillna(value)
        return out, f"Imputed {before_nulls} missing value(s) in '{column}' using mode ('{value}')."

    if strategy == "constant":
        if fill_value is None:
            raise ValueError("fill_value must be provided when strategy='constant'.")
        out[column] = out[column].fillna(fill_value)
        return out, f"Filled {before_nulls} missing value(s) in '{column}' with constant '{fill_value}'."

    raise ValueError(f"Unsupported imputation strategy: '{strategy}'.")


def handle_outliers(
    df: pd.DataFrame,
    column: str,
    method: str = "cap",
    multiplier: float = 1.5,
) -> tuple[pd.DataFrame, str]:
    """Cap (winsorize) or remove numeric IQR outliers in a single column."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found.")
    if not is_numeric_non_bool(df[column]):
        raise ValueError(f"Column '{column}' must be numeric to handle outliers.")

    info = detect_outliers_iqr(df[column], multiplier=multiplier)
    if info["count"] == 0 or info["lower_bound"] is None:
        return df.copy(), f"No IQR outliers detected in '{column}'."

    out = df.copy()
    lower = float(info["lower_bound"])
    upper = float(info["upper_bound"])

    if method == "cap":
        out[column] = out[column].clip(lower=lower, upper=upper)
        return (
            out,
            f"Capped {info['count']} outlier(s) in '{column}' to [{lower:.4g}, {upper:.4g}].",
        )
    if method == "remove":
        mask = out[column].isna() | ((out[column] >= lower) & (out[column] <= upper))
        before = len(out)
        out = out.loc[mask].reset_index(drop=True)
        removed = before - len(out)
        return out, f"Removed {removed} outlier row(s) from '{column}' outside [{lower:.4g}, {upper:.4g}]."

    raise ValueError("method must be 'cap' or 'remove'.")


def convert_column_type(
    df: pd.DataFrame, column: str, target_type: str
) -> tuple[pd.DataFrame, str]:
    """Convert a column safely to numeric, string, datetime, or category."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found.")

    out = df.copy()
    if target_type == "numeric":
        cleaned = out[column].astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False).str.strip()
        converted = pd.to_numeric(cleaned.where(out[column].notna(), np.nan), errors="coerce")
        new_nans = int(converted.isna().sum() - out[column].isna().sum())
        out[column] = converted
        return out, f"Converted '{column}' to numeric ({max(new_nans, 0)} unparseable value(s) became NaN)."

    if target_type == "string":
        out[column] = out[column].astype("string")
        return out, f"Converted '{column}' to string."

    if target_type == "datetime":
        converted = pd.to_datetime(out[column], errors="coerce")
        new_nans = int(converted.isna().sum() - out[column].isna().sum())
        out[column] = converted
        return out, f"Converted '{column}' to datetime ({max(new_nans, 0)} unparseable value(s) became NaT)."

    if target_type == "category":
        out[column] = out[column].astype("category")
        return out, f"Converted '{column}' to category."

    raise ValueError("target_type must be one of: 'numeric', 'string', 'datetime', 'category'.")
