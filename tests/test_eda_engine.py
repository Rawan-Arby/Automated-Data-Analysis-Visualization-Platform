from __future__ import annotations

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


def test_summaries_and_types(sample_so_df):
    types = get_column_types(sample_so_df)
    assert "WorkExp" in types["numeric"]
    assert "Country" in types["categorical"]

    num_sum = compute_numeric_summary(sample_so_df)
    assert not num_sum.empty
    assert "Skewness" in num_sum.columns

    cat_sum = compute_categorical_summary(sample_so_df)
    assert not cat_sum.empty
    assert "Entropy" in cat_sum.columns

    skew_df = detect_skewness_report(sample_so_df)
    assert not skew_df.empty


def test_correlations(sample_so_df):
    corr = compute_correlation_matrix(sample_so_df, method="spearman")
    assert "WorkExp" in corr.columns
    top_pairs = get_top_correlations(sample_so_df, method="spearman", top_n=5)
    assert not top_pairs.empty
    assert "Feature A" in top_pairs.columns


def test_parse_multi_value(sample_so_df):
    parsed = parse_multi_value_column(sample_so_df["LanguagesHaveWorkedWith"], sep=";", top_n=10)
    assert "Python" in parsed["Item"].values
    assert parsed["% of Respondents"].max() <= 100.0


def test_plotly_builders(sample_so_df):
    assert build_histogram(sample_so_df, "WorkExp").data
    assert build_box_plot(sample_so_df, "WorkExp", group_col="Age").data
    assert build_bar_chart(sample_so_df, "Role").data
    assert build_multi_value_bar(sample_so_df, "LanguagesHaveWorkedWith").data
    assert build_scatter_plot(sample_so_df, "WorkExp", "JobSat").data
    assert build_missingness_bar(sample_so_df).data
    assert build_group_aggregation_chart(sample_so_df, "Role", "WorkExp").data
    corr = compute_correlation_matrix(sample_so_df)
    assert build_correlation_heatmap(corr).data
