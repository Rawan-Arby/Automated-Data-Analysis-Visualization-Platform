"""Exploratory Data Analysis (EDA), multi-value parser, and Plotly chart builders."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engines.data_quality_engine import (
    HIDDEN_MISSING_TOKENS,
    detect_outliers_iqr,
    is_numeric_non_bool,
    is_text_like,
)


def get_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Classify DataFrame columns into numeric, categorical, datetime, boolean, and ID-like."""
    numeric: list[str] = []
    categorical: list[str] = []
    datetime_cols: list[str] = []
    boolean_cols: list[str] = []
    id_like: list[str] = []

    n_rows = len(df)
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            boolean_cols.append(col)
        elif pd.api.types.is_datetime64_any_dtype(s):
            datetime_cols.append(col)
        elif is_numeric_non_bool(s):
            numeric.append(col)
            if (
                n_rows >= 20
                and s.dropna().nunique() == n_rows
                and str(col).lower().endswith(("id", "index", "key"))
            ):
                id_like.append(col)
        else:
            categorical.append(col)
            if (
                n_rows >= 20
                and s.dropna().astype(str).nunique() / max(n_rows, 1) > 0.95
            ):
                id_like.append(col)

    return {
        "numeric": numeric,
        "categorical": categorical,
        "datetime": datetime_cols,
        "boolean": boolean_cols,
        "id_like": id_like,
    }


def compute_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics, skewness, kurtosis, and IQR outliers for numeric columns."""
    rows: list[dict[str, object]] = []
    for col in df.columns:
        if not is_numeric_non_bool(df[col]):
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        valid = s.dropna()
        if valid.empty:
            continue

        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        outlier_info = detect_outliers_iqr(valid)

        rows.append(
            {
                "Column": str(col),
                "Count": int(valid.count()),
                "Missing": int(s.isna().sum()),
                "Mean": round(float(valid.mean()), 4),
                "Median": round(float(valid.median()), 4),
                "Std": round(float(valid.std(ddof=1)), 4) if len(valid) > 1 else 0.0,
                "Min": round(float(valid.min()), 4),
                "Q1": round(q1, 4),
                "Q3": round(q3, 4),
                "IQR": round(q3 - q1, 4),
                "Max": round(float(valid.max()), 4),
                "Skewness": round(float(valid.skew()), 4) if len(valid) > 2 else 0.0,
                "Kurtosis": round(float(valid.kurt()), 4) if len(valid) > 3 else 0.0,
                "IQR Outliers": int(outlier_info["count"]),
            }
        )
    return pd.DataFrame(rows)


def compute_categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute frequency, cardinality, missing count, and Shannon entropy for categorical columns."""
    rows: list[dict[str, object]] = []
    for col in df.columns:
        if is_numeric_non_bool(df[col]) or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        s = df[col]
        valid = s.dropna().astype(str).str.strip()
        valid = valid[~valid.str.lower().isin(HIDDEN_MISSING_TOKENS)]
        missing_cnt = int(len(df) - len(valid))

        if valid.empty:
            rows.append(
                {
                    "Column": str(col),
                    "Valid Count": 0,
                    "Missing / Hidden": missing_cnt,
                    "Unique Values": 0,
                    "Top Value": "N/A",
                    "Top Count": 0,
                    "Top %": 0.0,
                    "Entropy": 0.0,
                }
            )
            continue

        vc = valid.value_counts()
        probs = vc.values / vc.sum()
        entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))

        rows.append(
            {
                "Column": str(col),
                "Valid Count": int(len(valid)),
                "Missing / Hidden": missing_cnt,
                "Unique Values": int(vc.shape[0]),
                "Top Value": str(vc.index[0]),
                "Top Count": int(vc.iloc[0]),
                "Top %": round(100.0 * float(vc.iloc[0]) / float(len(valid)), 2),
                "Entropy": round(entropy, 3),
            }
        )
    return pd.DataFrame(rows)


def compute_correlation_matrix(
    df: pd.DataFrame, method: str = "pearson"
) -> pd.DataFrame:
    """Compute a numeric correlation matrix using pearson, spearman, or kendall."""
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("method must be 'pearson', 'spearman', or 'kendall'.")
    num_cols = [c for c in df.columns if is_numeric_non_bool(df[c])]
    if len(num_cols) < 2:
        return pd.DataFrame()
    return df[num_cols].corr(method=method).round(4)


def get_top_correlations(
    df: pd.DataFrame,
    method: str = "pearson",
    min_abs: float = 0.0,
    top_n: int = 15,
) -> pd.DataFrame:
    """Return strongest unique column correlation pairs sorted by |r|."""
    corr = compute_correlation_matrix(df, method=method)
    if corr.empty:
        return pd.DataFrame(columns=["Feature A", "Feature B", "Correlation", "Abs Correlation"])

    pairs: list[dict[str, object]] = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if pd.isna(val):
                continue
            abs_val = abs(float(val))
            if abs_val >= min_abs:
                pairs.append(
                    {
                        "Feature A": str(cols[i]),
                        "Feature B": str(cols[j]),
                        "Correlation": round(float(val), 4),
                        "Abs Correlation": round(abs_val, 4),
                    }
                )
    if not pairs:
        return pd.DataFrame(columns=["Feature A", "Feature B", "Correlation", "Abs Correlation"])
    return (
        pd.DataFrame(pairs)
        .sort_values("Abs Correlation", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def parse_multi_value_column(
    series: pd.Series, sep: str = ";", top_n: int = 20
) -> pd.DataFrame:
    """Split delimiter-separated multi-select values and compute response/mention shares."""
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[~non_null.str.lower().isin(HIDDEN_MISSING_TOKENS)]
    n_respondents = len(non_null)
    if n_respondents == 0:
        return pd.DataFrame(columns=["Item", "Count", "% of Respondents", "% of Mentions"])

    exploded = non_null.str.split(sep).explode().str.strip()
    exploded = exploded[
        (exploded != "") & (~exploded.str.lower().isin(HIDDEN_MISSING_TOKENS))
    ]
    if exploded.empty:
        return pd.DataFrame(columns=["Item", "Count", "% of Respondents", "% of Mentions"])

    vc = exploded.value_counts().head(top_n)
    total_mentions = int(exploded.shape[0])

    return pd.DataFrame(
        {
            "Item": vc.index.astype(str),
            "Count": vc.values.astype(int),
            "% of Respondents": np.round(100.0 * vc.values / n_respondents, 2),
            "% of Mentions": np.round(100.0 * vc.values / total_mentions, 2),
        }
    )


def detect_skewness_report(df: pd.DataFrame) -> pd.DataFrame:
    """Classify skewness severity for all numeric columns."""
    rows: list[dict[str, object]] = []
    for col in df.columns:
        if not is_numeric_non_bool(df[col]):
            continue
        valid = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(valid) < 3:
            continue
        sk = float(valid.skew())
        abs_sk = abs(sk)
        if abs_sk < 0.5:
            label = "Approximately Symmetric"
        elif abs_sk < 1.0:
            label = "Moderately Skewed"
        else:
            label = "Highly Skewed"
        direction = "Right (+)" if sk > 0.1 else ("Left (-)" if sk < -0.1 else "Balanced")
        rows.append(
            {
                "Column": str(col),
                "Skewness": round(sk, 4),
                "Direction": direction,
                "Severity": label,
            }
        )
    return pd.DataFrame(rows)


def _style_figure(fig, title: str):
    fig.update_layout(
        title=title,
        template="plotly_white",
        margin=dict(l=30, r=20, t=52, b=35),
        height=430,
    )
    return fig


def build_histogram(
    df: pd.DataFrame, col: str, nbins: int = 30, color_col: str | None = None
):
    import plotly.express as px

    plot_df = df.dropna(subset=[col])
    kwargs = {"nbins": nbins}
    if color_col and color_col in plot_df.columns:
        kwargs["color"] = color_col
    fig = px.histogram(plot_df, x=col, **kwargs)
    return _style_figure(fig, f"Distribution of {col}")


def build_box_plot(df: pd.DataFrame, col: str, group_col: str | None = None):
    import plotly.express as px

    plot_df = df.dropna(subset=[col])
    if group_col and group_col in plot_df.columns:
        top_groups = plot_df[group_col].astype(str).value_counts().head(12).index
        filtered = plot_df[plot_df[group_col].astype(str).isin(top_groups)]
        fig = px.box(filtered, x=group_col, y=col, points="outliers")
        return _style_figure(fig, f"{col} by {group_col} (Top 12 Groups)")
    fig = px.box(plot_df, y=col, points="outliers")
    return _style_figure(fig, f"Box Plot of {col}")


def build_bar_chart(
    df: pd.DataFrame, col: str, top_n: int = 15, horizontal: bool = True
):
    import plotly.express as px

    if is_text_like(df[col]):
        valid = df[col].dropna().astype(str).str.strip()
        valid = valid[~valid.str.lower().isin(HIDDEN_MISSING_TOKENS)]
    else:
        valid = df[col].dropna().astype(str)

    vc = valid.value_counts().head(top_n).reset_index()
    vc.columns = [col, "Count"]
    if horizontal:
        vc = vc.sort_values("Count", ascending=True)
        fig = px.bar(vc, x="Count", y=col, orientation="h", text="Count")
    else:
        fig = px.bar(vc, x=col, y="Count", text="Count")
    return _style_figure(fig, f"Top {min(top_n, len(vc))} Values in {col}")


def build_multi_value_bar(
    df: pd.DataFrame, col: str, sep: str = ";", top_n: int = 15
):
    import plotly.express as px

    parsed = parse_multi_value_column(df[col], sep=sep, top_n=top_n)
    if parsed.empty:
        fig = px.bar(title=f"No valid items in {col}")
        return _style_figure(fig, f"No valid items in {col}")
    parsed = parsed.sort_values("Count", ascending=True)
    fig = px.bar(
        parsed,
        x="Count",
        y="Item",
        orientation="h",
        text="% of Respondents",
        hover_data=["% of Respondents", "% of Mentions"],
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    return _style_figure(fig, f"Top {len(parsed)} Items in {col} (split by '{sep}')")


def build_scatter_plot(
    df: pd.DataFrame, x_col: str, y_col: str, color_col: str | None = None
):
    import plotly.express as px

    cols = [x_col, y_col] + ([color_col] if color_col and color_col in df.columns else [])
    plot_df = df[cols].dropna(subset=[x_col, y_col])
    if len(plot_df) > 5000:
        plot_df = plot_df.sample(5000, random_state=42)
    kwargs = {"color": color_col} if color_col and color_col in df.columns else {}
    fig = px.scatter(plot_df, x=x_col, y=y_col, opacity=0.65, **kwargs)
    return _style_figure(fig, f"{y_col} vs {x_col}")


def build_correlation_heatmap(corr_df: pd.DataFrame):
    import plotly.express as px

    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    return _style_figure(fig, "Correlation Matrix Heatmap")


def build_missingness_bar(df: pd.DataFrame):
    import plotly.express as px

    rows = []
    n_rows = max(len(df), 1)
    for col in df.columns:
        nulls = int(df[col].isna().sum())
        hidden = 0
        if is_text_like(df[col]):
            cleaned = df[col].dropna().astype(str).str.strip().str.lower()
            hidden = int(cleaned.isin(HIDDEN_MISSING_TOKENS).sum())
        pct = round(100.0 * (nulls + hidden) / n_rows, 2)
        rows.append({"Column": str(col), "Missing %": pct})

    miss_df = pd.DataFrame(rows).sort_values("Missing %", ascending=True)
    fig = px.bar(miss_df, x="Missing %", y="Column", orientation="h", text="Missing %")
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    return _style_figure(fig, "Effective Missing Values by Column (%)")


def build_group_aggregation_chart(
    df: pd.DataFrame,
    group_col: str,
    num_col: str,
    agg: str = "median",
    top_n: int = 15,
):
    import plotly.express as px

    if agg not in {"mean", "median", "sum", "count"}:
        raise ValueError("agg must be one of: 'mean', 'median', 'sum', 'count'.")
    valid = df[[group_col, num_col]].dropna()
    grouped = getattr(valid.groupby(group_col)[num_col], agg)().reset_index()
    grouped.columns = [group_col, f"{agg.title()} of {num_col}"]
    metric_col = grouped.columns[1]
    grouped = grouped.sort_values(metric_col, ascending=False).head(top_n)
    grouped = grouped.sort_values(metric_col, ascending=True)
    fig = px.bar(grouped, x=metric_col, y=group_col, orientation="h")
    return _style_figure(fig, f"{agg.title()} {num_col} by {group_col} (Top {len(grouped)})")
