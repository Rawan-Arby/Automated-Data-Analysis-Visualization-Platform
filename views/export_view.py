"""View for exporting cleaned datasets and HTML/PDF/Excel/log audit reports."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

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
from engines.stackoverflow_insights import (
    answer_all_questions,
    detect_stackoverflow_dataset,
    insights_to_summary_df,
)
from views.ui_components import render_page_nav, require_working_df


def _save_local(filename: str, data: bytes) -> Path:
    reports_dir = Path(__file__).resolve().parent.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / filename
    out_path.write_bytes(data)
    return out_path


def render_export() -> None:
    render_page_nav("export", st.session_state.get("dataset_name"))
    df = require_working_df()
    if df is None:
        return

    dataset_name = st.session_state.get("dataset_name", "dataset")
    file_hash = st.session_state.get("file_hash", "N/A")
    cleaning_log = st.session_state.get("cleaning_log", [])

    include_survey = st.checkbox(
        "Include Stack Overflow Q1–Q22 summary if schema matches",
        value=True,
        key="exp_inc_survey",
    )

    audit = audit_dataframe(df)
    num_summary = compute_numeric_summary(df)
    insights_df = None
    if include_survey and detect_stackoverflow_dataset(df)["is_match"]:
        insights_df = insights_to_summary_df(answer_all_questions(df))

    stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in dataset_name)[:40].strip("_") or "dataset"
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_bytes = dataframe_to_csv_bytes(df)
    xlsx_bytes = dataframe_to_excel_bytes(
        df,
        audit_report=audit,
        cleaning_log=cleaning_log,
        numeric_summary=num_summary,
        dataset_name=dataset_name,
    )
    html_str = generate_html_report(
        df,
        dataset_name=dataset_name,
        audit_report=audit,
        cleaning_log=cleaning_log,
        file_hash=file_hash,
        numeric_summary=num_summary,
        insights_summary=insights_df,
    )
    html_bytes = html_str.encode("utf-8")
    pdf_bytes = generate_pdf_report(
        df,
        dataset_name=dataset_name,
        audit_report=audit,
        cleaning_log=cleaning_log,
        file_hash=file_hash,
        numeric_summary=num_summary,
        insights_summary=insights_df,
    )
    log_txt = cleaning_log_to_text(cleaning_log, dataset_name=dataset_name).encode("utf-8")
    log_json = cleaning_log_to_json_bytes(
        cleaning_log,
        dataset_name=dataset_name,
        file_hash=file_hash,
        audit_report=audit,
    )

    st.subheader("Download Cleaned Data & Reports")
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        "Cleaned Dataset (.csv)",
        data=csv_bytes,
        file_name=f"{stem}_cleaned.csv",
        mime="text/csv",
        use_container_width=True,
    )
    c2.download_button(
        "Excel Audit Workbook (.xlsx)",
        data=xlsx_bytes,
        file_name=f"{stem}_audit.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    c3.download_button(
        "HTML5 Quality Report (.html)",
        data=html_bytes,
        file_name=f"{stem}_report.html",
        mime="text/html",
        use_container_width=True,
    )

    c4, c5, c6 = st.columns(3)
    c4.download_button(
        "PDF Summary Report (.pdf)",
        data=pdf_bytes,
        file_name=f"{stem}_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
    c5.download_button(
        "Cleaning Log (.txt)",
        data=log_txt,
        file_name=f"{stem}_cleaning_log.txt",
        mime="text/plain",
        use_container_width=True,
    )
    c6.download_button(
        "Audit Metadata (.json)",
        data=log_json,
        file_name=f"{stem}_audit.json",
        mime="application/json",
        use_container_width=True,
    )

    if st.button("Save HTML & PDF Copies to local reports/ Folder", key="btn_save_local"):
        p_html = _save_local(f"{stem}_{ts_tag}_report.html", html_bytes)
        p_pdf = _save_local(f"{stem}_{ts_tag}_report.pdf", pdf_bytes)
        st.success(f"Saved `{p_html.name}` and `{p_pdf.name}` inside `reports/`.")

    with st.expander("Preview HTML5 Report"):
        components.html(html_str, height=580, scrolling=True)
