from __future__ import annotations

import numpy as np
import pandas as pd

from engines.data_quality_engine import (
    audit_dataframe,
    compute_file_hashes,
    compute_sha256,
    convert_column_type,
    count_hidden_missing,
    detect_multi_value_columns,
    detect_outliers_iqr,
    detect_outliers_zscore,
    drop_columns,
    drop_exact_duplicates,
    handle_outliers,
    impute_column_missing,
    normalize_hidden_missing,
    standardize_text_casing,
    trim_text_whitespace,
)


def test_file_hashes():
    payload = b"hello software quality"
    sha = compute_sha256(payload)
    all_h = compute_file_hashes(payload)
    assert len(sha) == 64
    assert all_h["sha256"] == sha
    assert len(all_h["sha1"]) == 40
    assert len(all_h["md5"]) == 32
    assert all_h["size_bytes"] == len(payload)


def test_hidden_missing_and_audit(sample_so_df):
    assert count_hidden_missing(sample_so_df["Education"]) == 1
    assert count_hidden_missing(sample_so_df["AIDaily"]) == 2
    report = audit_dataframe(sample_so_df)
    assert report["rows"] == 13
    assert report["duplicate_rows"] == 1
    assert report["total_hidden_missing"] >= 3
    assert 0 <= report["quality_score"] <= 100


def test_cleaning_operations_non_destructive(sample_so_df):
    orig_len = len(sample_so_df)
    df1, _ = trim_text_whitespace(sample_so_df)
    assert df1.loc[0, "Country"] == "Egypt"
    assert sample_so_df.loc[0, "Country"] == "  Egypt  "

    df2, _ = normalize_hidden_missing(df1)
    assert pd.isna(df2.loc[2, "Education"])
    assert pd.isna(df2.loc[3, "AIDaily"])

    df3, _ = drop_exact_duplicates(df2)
    assert len(df3) == orig_len - 1
    assert len(sample_so_df) == orig_len


def test_standardize_casing_and_drop_columns(sample_so_df):
    df_low, _ = standardize_text_casing(sample_so_df, ["Country"], mode="lower")
    assert df_low.loc[1, "Country"] == "united states"
    df_drop, _ = drop_columns(sample_so_df, ["OrgSize"])
    assert "OrgSize" not in df_drop.columns


def test_outlier_detection_and_handling(sample_so_df):
    info_iqr = detect_outliers_iqr(sample_so_df["ConvertedCompYearly"])
    assert info_iqr["count"] >= 1
    info_z = detect_outliers_zscore(sample_so_df["ConvertedCompYearly"])
    assert info_z["count"] >= 1

    capped, _ = handle_outliers(sample_so_df, "ConvertedCompYearly", method="cap")
    assert capped["ConvertedCompYearly"].max() < sample_so_df["ConvertedCompYearly"].max()

    removed, _ = handle_outliers(sample_so_df, "ConvertedCompYearly", method="remove")
    assert len(removed) < len(sample_so_df)


def test_impute_and_convert():
    df = pd.DataFrame({"num": [1.0, 2.0, np.nan, 4.0], "price": ["$1,000", "$2,500", "bad", None]})
    imp, _ = impute_column_missing(df, "num", strategy="median")
    assert imp["num"].isna().sum() == 0
    assert imp.loc[2, "num"] == 2.0

    conv, _ = convert_column_type(df, "price", "numeric")
    assert conv.loc[0, "price"] == 1000.0
    assert pd.isna(conv.loc[2, "price"])


def test_detect_multi_value_columns(sample_so_df):
    mv = detect_multi_value_columns(sample_so_df, sep=";")
    names = {item["column"] for item in mv}
    assert "LanguagesHaveWorkedWith" in names
    assert "Databases" in names
