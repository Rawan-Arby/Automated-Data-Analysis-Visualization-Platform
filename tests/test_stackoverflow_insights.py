from __future__ import annotations

from engines.stackoverflow_insights import (
    answer_all_questions,
    detect_stackoverflow_dataset,
    insights_to_summary_df,
)


def test_detects_stackoverflow_schema(sample_so_df):
    det = detect_stackoverflow_dataset(sample_so_df)
    assert det["is_match"] is True
    assert det["core_hits"] >= 8
    results = answer_all_questions(sample_so_df, sep=";")
    assert len(results) == 22
    assert results[0]["id"] == "Q1"
    assert results[-1]["id"] == "Q22"
    answered = sum(1 for r in results if r["status"] == "answered")
    assert answered >= 19

    summary_df = insights_to_summary_df(results)
    assert len(summary_df) == 22
    assert "Key Finding" in summary_df.columns


def test_graceful_skip_on_unrelated_dataset(generic_sales_df):
    det = detect_stackoverflow_dataset(generic_sales_df)
    assert det["is_match"] is False
    assert "does not appear" in det["message"]
