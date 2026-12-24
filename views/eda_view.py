"""Views for Exploratory Data Analysis (EDA) and Interactive Visualization."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from engines.data_quality_engine import (
    detect_outliers_iqr,
    detect_outliers_zscore,
    is_numeric_non_bool,
    is_text_like,
)
from engines.eda_engine import (
    build_bar_chart,
    build_box_plot,
    build_correlation_heatmap,
    build_group_aggregation_chart,
    build_histogram,
    build_missingness_bar,
    build_multi_value_bar,
    build_scatter_plot,
    compute_categorical_summary,
    compute_correlation_matrix,
    compute_numeric_summary,
    detect_skewness_report,
    get_column_types,
    get_top_correlations,
    parse_multi_value_column,
)
from views.ui_components import render_page_nav, require_working_df


def render_eda() -> None:
    render_page_nav("eda", st.session_state.get("dataset_name"))
    df = require_working_df()
    if df is None:
        return

    col_types = get_column_types(df)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Numeric Cols", len(col_types["numeric"]))
    k2.metric("Categorical Cols", len(col_types["categorical"]))
    k3.metric("Datetime Cols", len(col_types["datetime"]))
    k4.metric("Boolean Cols", len(col_types["boolean"]))

    t_num, t_cat, t_corr, t_out, t_mv = st.tabs(
        ["Numeric & Skewness", "Categorical", "Correlations", "Outliers", "Multi-Value Fields"]
    )

    with t_num:
        num_df = compute_numeric_summary(df)
        if num_df.empty:
            st.info("No numeric columns detected.")
        else:
            st.dataframe(num_df, use_container_width=True, hide_index=True)
            st.subheader("Skewness Diagnostics")
            st.dataframe(detect_skewness_report(df), use_container_width=True, hide_index=True)

    with t_cat:
        cat_df = compute_categorical_summary(df)
        if cat_df.empty:
            st.info("No categorical columns detected.")
        else:
            st.dataframe(cat_df, use_container_width=True, hide_index=True)

    with t_corr:
        method = st.selectbox(
            "Correlation method", options=["pearson", "spearman", "kendall"], key="eda_corr_method"
        )
        corr_df = compute_correlation_matrix(df, method=method)
        if corr_df.empty:
            st.info("Need at least two numeric columns to compute correlations.")
        else:
            st.plotly_chart(build_correlation_heatmap(corr_df), use_container_width=True)
            st.subheader("Strongest Feature Pairs")
            st.dataframe(
                get_top_correlations(df, method=method, top_n=15),
                use_container_width=True,
                hide_index=True,
            )

    with t_out:
        num_cols = [c for c in df.columns if is_numeric_non_bool(df[c])]
        if not num_cols:
            st.info("No numeric columns available for outlier diagnostics.")
        else:
            rows = []
            for col in num_cols:
                iqr_res = detect_outliers_iqr(df[col])
                z_res = detect_outliers_zscore(df[col])
                rows.append(
                    {
                        "Column": col,
                        "IQR Outliers": iqr_res["count"],
                        "IQR %": iqr_res["pct"],
                        "Lower Fence": iqr_res["lower_bound"],
                        "Upper Fence": iqr_res["upper_bound"],
                        "Z-Score (>3) Outliers": z_res["count"],
                        "Z-Score %": z_res["pct"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with t_mv:
        txt_cols = [c for c in df.columns if is_text_like(df[c])]
        if not txt_cols:
            st.info("No text columns available.")
        else:
            mv_col = st.selectbox("Column to split", options=txt_cols, key="eda_mv_col")
            sep = st.text_input("Delimiter", value=";", max_chars=3, key="eda_mv_sep") or ";"
            top_n = st.slider("Top items", min_value=5, max_value=30, value=15, key="eda_mv_topn")
            parsed = parse_multi_value_column(df[mv_col], sep=sep, top_n=top_n)
            if parsed.empty:
                st.info("No valid items found for that delimiter.")
            else:
                st.plotly_chart(build_multi_value_bar(df, mv_col, sep=sep, top_n=top_n), use_container_width=True)
                st.dataframe(parsed, use_container_width=True, hide_index=True)


def render_visualization() -> None:
    render_page_nav("visualization", st.session_state.get("dataset_name"))
    df = require_working_df()
    if df is None:
        return

    num_cols = [c for c in df.columns if is_numeric_non_bool(df[c])]
    cat_cols = [c for c in df.columns if not is_numeric_non_bool(df[c])]

    chart_type = st.selectbox(
        "Choose chart type",
        options=[
            "Bar Chart (Top Categories)",
            "Multi-Value Bar Chart (Split by ';')",
            "Histogram (Numeric Distribution)",
            "Box Plot (Outliers / Groups)",
            "Scatter Plot (Numeric vs Numeric)",
            "Group Aggregation (Mean/Median/Sum/Count)",
            "Missing Values Overview",
            "Correlation Heatmap",
        ],
        key="viz_chart_type",
    )

    if chart_type == "Bar Chart (Top Categories)":
        col = st.selectbox("Column", options=list(df.columns), key="viz_bar_col")
        top_n = st.slider("Top N", 5, 30, 15, key="viz_bar_topn")
        horiz = st.checkbox("Horizontal bars", value=True, key="viz_bar_h")
        st.plotly_chart(build_bar_chart(df, col, top_n=top_n, horizontal=horiz), use_container_width=True)

    elif chart_type == "Multi-Value Bar Chart (Split by ';')":
        txt_cols = [c for c in df.columns if is_text_like(df[c])]
        if not txt_cols:
            st.info("No text columns available.")
        else:
            col = st.selectbox("Multi-value column", options=txt_cols, key="viz_mv_col")
            sep = st.text_input("Delimiter", value=";", max_chars=3, key="viz_mv_sep") or ";"
            top_n = st.slider("Top N", 5, 30, 15, key="viz_mv_topn")
            st.plotly_chart(build_multi_value_bar(df, col, sep=sep, top_n=top_n), use_container_width=True)

    elif chart_type == "Histogram (Numeric Distribution)":
        if not num_cols:
            st.info("No numeric columns available.")
        else:
            col = st.selectbox("Numeric column", options=num_cols, key="viz_hist_col")
            nbins = st.slider("Bins", 5, 100, 30, key="viz_hist_bins")
            color_col = st.selectbox("Optional color group", options=["(none)"] + cat_cols, key="viz_hist_color")
            st.plotly_chart(
                build_histogram(df, col, nbins=nbins, color_col=None if color_col == "(none)" else color_col),
                use_container_width=True,
            )

    elif chart_type == "Box Plot (Outliers / Groups)":
        if not num_cols:
            st.info("No numeric columns available.")
        else:
            col = st.selectbox("Numeric column", options=num_cols, key="viz_box_col")
            grp = st.selectbox("Optional grouping column", options=["(none)"] + cat_cols, key="viz_box_grp")
            st.plotly_chart(
                build_box_plot(df, col, group_col=None if grp == "(none)" else grp),
                use_container_width=True,
            )

    elif chart_type == "Scatter Plot (Numeric vs Numeric)":
        if len(num_cols) < 2:
            st.info("Need at least two numeric columns for a scatter plot.")
        else:
            c1, c2, c3 = st.columns(3)
            x_col = c1.selectbox("X axis", options=num_cols, index=0, key="viz_sc_x")
            y_col = c2.selectbox("Y axis", options=num_cols, index=1, key="viz_sc_y")
            color_col = c3.selectbox("Color group (optional)", options=["(none)"] + cat_cols, key="viz_sc_c")
            st.plotly_chart(
                build_scatter_plot(df, x_col, y_col, color_col=None if color_col == "(none)" else color_col),
                use_container_width=True,
            )

    elif chart_type == "Group Aggregation (Mean/Median/Sum/Count)":
        if not num_cols or not cat_cols:
            st.info("Need at least one categorical and one numeric column.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            g_col = c1.selectbox("Group by", options=cat_cols, key="viz_grp_cat")
            n_col = c2.selectbox("Metric", options=num_cols, key="viz_grp_num")
            agg = c3.selectbox("Aggregation", options=["median", "mean", "sum", "count"], key="viz_grp_agg")
            top_n = c4.slider("Top N groups", 5, 25, 12, key="viz_grp_topn")
            st.plotly_chart(build_group_aggregation_chart(df, g_col, n_col, agg=agg, top_n=top_n), use_container_width=True)

    elif chart_type == "Missing Values Overview":
        st.plotly_chart(build_missingness_bar(df), use_container_width=True)

    elif chart_type == "Correlation Heatmap":
        method = st.selectbox("Method", options=["pearson", "spearman", "kendall"], key="viz_corr_m")
        corr = compute_correlation_matrix(df, method=method)
        if corr.empty:
            st.info("Need at least two numeric columns.")
        else:
            st.plotly_chart(build_correlation_heatmap(corr), use_container_width=True)
