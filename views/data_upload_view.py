"""Views for Dashboard/Upload, Data Explorer, and Data Cleaning Studio."""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from engines.data_quality_engine import (
    audit_dataframe,
    compute_file_hashes,
    convert_column_type,
    drop_columns,
    drop_exact_duplicates,
    handle_outliers,
    impute_column_missing,
    is_numeric_non_bool,
    is_text_like,
    normalize_hidden_missing,
    standardize_text_casing,
    trim_text_whitespace,
)
from engines.eda_engine import parse_multi_value_column
from views.ui_components import render_page_nav, require_working_df


def _load_uploaded_file(uploaded_file, sheet_name: str | None = None) -> pd.DataFrame:
    raw = uploaded_file.getvalue()
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(raw))
    return pd.read_excel(io.BytesIO(raw), sheet_name=sheet_name or 0)


def _record_clean_step(cleaned_df: pd.DataFrame, msg: str) -> None:
    st.session_state["working_df"] = cleaned_df
    st.session_state["cleaning_log"].append(msg)
    st.success(msg)
    st.rerun()


def render_dashboard() -> None:
    render_page_nav("dashboard", st.session_state.get("dataset_name"))

    uploaded = st.file_uploader(
        "Upload any dataset (CSV or Excel)",
        type=["csv", "xlsx", "xls"],
        key="main_file_uploader",
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        hashes = compute_file_hashes(raw_bytes)
        selected_sheet = None
        sheet_names: list[str] = []

        if uploaded.name.lower().endswith((".xlsx", ".xls")):
            xls = pd.ExcelFile(io.BytesIO(raw_bytes))
            sheet_names = list(xls.sheet_names)
            default_idx = (
                sheet_names.index("Student Dataset")
                if "Student Dataset" in sheet_names
                else 0
            )
            selected_sheet = st.selectbox(
                "Select Excel worksheet",
                options=sheet_names,
                index=default_idx,
                key="excel_sheet_selector",
            )

        signature = f"{hashes['sha256']}::{selected_sheet or 'csv'}"
        if st.session_state.get("file_signature") != signature:
            df = _load_uploaded_file(uploaded, selected_sheet)
            label = (
                f"{uploaded.name} [{selected_sheet}]"
                if selected_sheet
                else uploaded.name
            )
            st.session_state["original_df"] = df.copy()
            st.session_state["working_df"] = df.copy()
            st.session_state["dataset_name"] = label
            st.session_state["file_hash"] = hashes["sha256"]
            st.session_state["file_hashes"] = hashes
            st.session_state["file_signature"] = signature
            st.session_state["excel_sheets"] = sheet_names
            st.session_state["cleaning_log"] = []
            st.session_state["preprocess_result"] = None
            st.rerun()

    df = st.session_state.get("working_df")
    if df is None:
        st.info(
            "Upload your CSV or Excel file above (for example, "
            "`StackOverflow_Developer_Survey_2026_Dataset.xlsx`) to populate the studio."
        )
        return

    report = audit_dataframe(df)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Rows", f"{report['rows']:,}")
    c2.metric("Columns", f"{report['columns']:,}")
    c3.metric("Completeness", f"{report['completeness_pct']}%")
    c4.metric("Hidden Missing", f"{report['total_hidden_missing']:,}")
    c5.metric("Duplicates", f"{report['duplicate_rows']:,}")
    c6.metric("Quality Score", f"{report['quality_score']}/100")

    with st.expander("File Integrity & Hash Calculator"):
        hashes = st.session_state.get("file_hashes", {})
        if hashes:
            st.code(
                f"SHA-256 : {hashes.get('sha256', 'N/A')}\n"
                f"SHA-1   : {hashes.get('sha1', 'N/A')}\n"
                f"MD5     : {hashes.get('md5', 'N/A')}\n"
                f"Size    : {hashes.get('size_bytes', 0):,} bytes",
                language="text",
            )
            verify_input = st.text_input(
                "Paste an expected SHA-256 / SHA-1 / MD5 hash to verify integrity",
                value="",
                key="hash_verify_input",
            ).strip().lower()
            if verify_input:
                valid = verify_input in {
                    str(hashes.get("sha256", "")).lower(),
                    str(hashes.get("sha1", "")).lower(),
                    str(hashes.get("md5", "")).lower(),
                }
                if valid:
                    st.success("Hash verified: the uploaded file matches exactly.")
                else:
                    st.error("Hash mismatch: the entered digest does not match this file.")
        else:
            st.caption("No hash metadata stored.")

    mv_cols = report.get("multi_value_columns", [])
    if mv_cols:
        with st.expander(f"Detected Multi-Value Columns ({len(mv_cols)})"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Column": item["column"],
                            "Multi-Value Rows %": item["multi_value_row_pct"],
                            "Unique Tokens": item["unique_tokens"],
                            "Avg Items / Row": item["avg_items_per_row"],
                            "Top Samples": ", ".join(item["sample_top_items"]),
                        }
                        for item in mv_cols
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    st.subheader("Column Quality Summary")
    st.dataframe(report["column_report"], use_container_width=True, hide_index=True)


def render_explorer() -> None:
    render_page_nav("explorer", st.session_state.get("dataset_name"))
    df = require_working_df()
    if df is None:
        return

    c_sel, c_rows, c_sort = st.columns([2, 1, 1])
    with c_sel:
        selected_cols = st.multiselect(
            "Columns to display",
            options=list(df.columns),
            default=list(df.columns[: min(10, len(df.columns))]),
            key="explorer_cols",
        )
    max_rows = max(1, min(1000, len(df)))
    with c_rows:
        n_rows = st.slider(
            "Rows to preview",
            min_value=1,
            max_value=max_rows,
            value=min(50, max_rows),
            key="explorer_rows",
        )
    with c_sort:
        sort_col = st.selectbox(
            "Sort by",
            options=["(original order)"] + list(df.columns),
            key="explorer_sort_col",
        )

    search_text = st.text_input(
        "Quick text search across displayed columns",
        value="",
        key="explorer_search",
    )

    if not selected_cols:
        st.info("Select at least one column to view the table.")
        return

    view_df = df[selected_cols].copy()
    if search_text.strip():
        needle = search_text.strip().lower()
        mask = view_df.astype(str).apply(
            lambda col: col.str.lower().str.contains(needle, na=False, regex=False)
        )
        view_df = view_df[mask.any(axis=1)]

    if sort_col != "(original order)" and sort_col in df.columns:
        asc = st.checkbox("Ascending sort", value=True, key="explorer_sort_asc")
        try:
            idx = df.loc[view_df.index, sort_col].sort_values(ascending=asc, na_position="last").index
            view_df = view_df.loc[idx]
        except TypeError:
            pass

    st.caption(f"Showing {min(n_rows, len(view_df)):,} of {len(view_df):,} matching row(s).")
    st.dataframe(view_df.head(n_rows), use_container_width=True)

    with st.expander("Schema & Missing Value Breakdown"):
        st.dataframe(
            audit_dataframe(df)["column_report"],
            use_container_width=True,
            hide_index=True,
        )

    text_cols = [c for c in df.columns if is_text_like(df[c])]
    if text_cols:
        with st.expander("Multi-Value Field Inspector (semicolon-separated)"):
            mv_col = st.selectbox("Select column", options=text_cols, key="explorer_mv_col")
            sep = st.text_input("Delimiter", value=";", max_chars=3, key="explorer_mv_sep") or ";"
            st.dataframe(
                parse_multi_value_column(df[mv_col], sep=sep, top_n=25),
                use_container_width=True,
                hide_index=True,
            )


def render_cleaning() -> None:
    render_page_nav("cleaning", st.session_state.get("dataset_name"))
    df = require_working_df()
    if df is None:
        return

    before = audit_dataframe(df)
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Rows", f"{before['rows']:,}")
    b2.metric("Missing (NaN)", f"{before['total_nulls']:,}")
    b3.metric("Hidden Missing", f"{before['total_hidden_missing']:,}")
    b4.metric("Exact Duplicates", f"{before['duplicate_rows']:,}")
    b5.metric("Quality Score", f"{before['quality_score']}/100")

    st.subheader("One-Click Safe Cleaning Actions")
    a1, a2, a3, a4 = st.columns(4)

    if a1.button("Trim Whitespace", use_container_width=True, key="btn_trim"):
        cleaned, msg = trim_text_whitespace(df)
        _record_clean_step(cleaned, msg)

    if a2.button("Normalize Hidden NaNs", use_container_width=True, key="btn_hidden"):
        cleaned, msg = normalize_hidden_missing(df)
        _record_clean_step(cleaned, msg)

    if a3.button("Drop Duplicates", use_container_width=True, key="btn_dups"):
        cleaned, msg = drop_exact_duplicates(df)
        _record_clean_step(cleaned, msg)

    if a4.button("Reset to Original", use_container_width=True, key="btn_reset"):
        st.session_state["working_df"] = st.session_state["original_df"].copy()
        st.session_state["cleaning_log"].append("Reset dataset back to original upload.")
        st.session_state["preprocess_result"] = None
        st.rerun()

    st.subheader("Targeted Cleaning Tools")
    t1, t2, t3, t4, t5 = st.tabs(
        ["Impute Missing", "Outliers (IQR)", "Text Casing", "Drop Columns", "Convert Type"]
    )

    with t1:
        col = st.selectbox("Column", options=list(df.columns), key="clean_imp_col")
        strategies = ["mode", "constant", "drop_rows"]
        if is_numeric_non_bool(df[col]):
            strategies = ["median", "mean", "mode", "constant", "drop_rows"]
        strategy = st.selectbox("Strategy", options=strategies, key="clean_imp_strat")
        fill_val = None
        if strategy == "constant":
            fill_val = st.text_input("Constant fill value", value="Unknown", key="clean_imp_val")
        if st.button("Apply Imputation", key="btn_apply_imp"):
            try:
                if strategy == "constant" and is_numeric_non_bool(df[col]):
                    fill_val = float(fill_val)  # type: ignore[arg-type]
                cleaned, msg = impute_column_missing(df, col, strategy=strategy, fill_value=fill_val)
                _record_clean_step(cleaned, msg)
            except Exception as exc:
                st.error(str(exc))

    with t2:
        num_cols = [c for c in df.columns if is_numeric_non_bool(df[c])]
        if not num_cols:
            st.info("No numeric columns available for outlier handling.")
        else:
            o_col = st.selectbox("Numeric column", options=num_cols, key="clean_out_col")
            o_method = st.radio("Action", options=["cap", "remove"], horizontal=True, key="clean_out_method")
            o_mult = st.slider("IQR multiplier", min_value=1.0, max_value=3.0, value=1.5, step=0.1, key="clean_out_mult")
            if st.button("Handle Outliers", key="btn_apply_out"):
                cleaned, msg = handle_outliers(df, o_col, method=o_method, multiplier=o_mult)
                _record_clean_step(cleaned, msg)

    with t3:
        txt_cols = [c for c in df.columns if is_text_like(df[c])]
        if not txt_cols:
            st.info("No text columns available.")
        else:
            c_cols = st.multiselect("Text columns", options=txt_cols, key="clean_case_cols")
            c_mode = st.selectbox("Casing mode", options=["title", "lower", "upper"], key="clean_case_mode")
            if st.button("Standardize Casing", key="btn_apply_case"):
                if not c_cols:
                    st.warning("Select at least one text column.")
                else:
                    cleaned, msg = standardize_text_casing(df, c_cols, mode=c_mode)
                    _record_clean_step(cleaned, msg)

    with t4:
        d_cols = st.multiselect("Columns to drop", options=list(df.columns), key="clean_drop_cols")
        if st.button("Drop Selected Columns", key="btn_apply_drop"):
            cleaned, msg = drop_columns(df, d_cols)
            _record_clean_step(cleaned, msg)

    with t5:
        conv_col = st.selectbox("Column to convert", options=list(df.columns), key="clean_conv_col")
        target_t = st.selectbox("Target dtype", options=["numeric", "string", "datetime", "category"], key="clean_conv_type")
        if st.button("Convert Column Type", key="btn_apply_conv"):
            cleaned, msg = convert_column_type(df, conv_col, target_t)
            _record_clean_step(cleaned, msg)

    st.subheader("Cleaning History Log")
    log = st.session_state.get("cleaning_log", [])
    if not log:
        st.info("No cleaning actions applied yet.")
    else:
        for i, entry in enumerate(log, start=1):
            st.markdown(f"{i}. {entry}")
