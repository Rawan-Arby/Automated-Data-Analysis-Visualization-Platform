from __future__ import annotations

import io
import json

import pandas as pd

from engines.data_quality_engine import audit_dataframe
from engines.eda_engine import compute_numeric_summary
from engines.export_engine import (
    cleaning_log_to_json_bytes,
    cleaning_log_to_text,
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    generate_html_report,
    generate_pdf_report,
)


def test_csv_excel_and_logs(sample_so_df):
    audit = audit_dataframe(sample_so_df)
    num_sum = compute_numeric_summary(sample_so_df)
    log = ["Trimmed whitespace.", "Dropped 1 duplicate."]

    csv_b = dataframe_to_csv_bytes(sample_so_df)
    assert csv_b.startswith(b"\xef\xbb\xbf")

    xlsx_b = dataframe_to_excel_bytes(
        sample_so_df,
        audit_report=audit,
        cleaning_log=log,
        numeric_summary=num_sum,
        dataset_name="Test <SO2026>",
    )
    xl = pd.ExcelFile(io.BytesIO(xlsx_b))
    assert "Cleaned Data" in xl.sheet_names
    assert "Quality Summary" in xl.sheet_names
    assert "Column Audit" in xl.sheet_names
    assert "Cleaning Log" in xl.sheet_names

    txt = cleaning_log_to_text(log, "Test")
    assert "1. Trimmed whitespace." in txt

    js = json.loads(cleaning_log_to_json_bytes(log, "Test", "abc123", audit).decode("utf-8"))
    assert js["sha256"] == "abc123"
    assert len(js["cleaning_actions"]) == 2


def test_html_and_pdf_reports(sample_so_df):
    audit = audit_dataframe(sample_so_df)
    num_sum = compute_numeric_summary(sample_so_df)
    log = ["Normalized <hidden> tokens & duplicates."]

    html_doc = generate_html_report(
        sample_so_df,
        dataset_name="Survey & <Test>",
        audit_report=audit,
        cleaning_log=log,
        file_hash="deadbeef",
        numeric_summary=num_sum,
    )
    assert "Survey &amp; &lt;Test&gt;" in html_doc
    assert "deadbeef" in html_doc

    pdf_b = generate_pdf_report(
        sample_so_df,
        dataset_name="Survey & <Test>",
        audit_report=audit,
        cleaning_log=log,
        file_hash="deadbeef",
        numeric_summary=num_sum,
    )
    assert pdf_b.startswith(b"%PDF-")
    assert len(pdf_b) > 1000
