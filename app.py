"""Main entrypoint for the Automated Data Analysis & Visualization Platform."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engines.data_quality_engine import audit_dataframe
from views.data_upload_view import (
    render_cleaning,
    render_dashboard,
    render_explorer,
)
from views.eda_view import render_eda, render_visualization
from views.export_view import render_export
from views.preprocess_view import render_preprocessing
from views.stackoverflow_view import render_survey_insights

st.set_page_config(
    page_title="Automated Data Analysis & Visualization Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize session state keys safely
for key, default in (
    ("working_df", None),
    ("original_df", None),
    ("dataset_name", None),
    ("file_hash", "N/A"),
    ("file_hashes", {}),
    ("cleaning_log", []),
    ("preprocess_result", None),
    ("so_column_overrides", {}),
):
    if key not in st.session_state:
        st.session_state[key] = default

NAV_ITEMS = {
    "1. Dashboard": render_dashboard,
    "2. Data Explorer": render_explorer,
    "3. Data Cleaning": render_cleaning,
    "4. EDA": render_eda,
    "5. Visualization": render_visualization,
    "6. Preprocessing": render_preprocessing,
    "7. Export Reports": render_export,
    "8. Survey Insights (Q1–Q22)": render_survey_insights,
}

with st.sidebar:
    st.title("Data Quality Studio")
    st.caption("Automated Data Analysis & Visualization Platform")
    selected = st.radio("Navigation", list(NAV_ITEMS.keys()), key="sidebar_nav")
    st.divider()

    active_df = st.session_state.get("working_df")
    if active_df is not None:
        st.success(f"Loaded: {st.session_state['dataset_name']}")
        score = audit_dataframe(active_df)["quality_score"]
        st.caption(
            f"Rows: {len(active_df):,}  |  Cols: {active_df.shape[1]}  |  Score: {score}/100"
        )
        if st.button("Clear Active Dataset", use_container_width=True, key="sidebar_clear"):
            for k in (
                "working_df",
                "original_df",
                "dataset_name",
                "file_hash",
                "file_hashes",
                "file_signature",
                "cleaning_log",
                "preprocess_result",
                "so_column_overrides",
            ):
                st.session_state[k] = [] if k == "cleaning_log" else ({} if k in {"file_hashes", "so_column_overrides"} else None)
            st.rerun()
    else:
        st.info("No dataset loaded yet.")

NAV_ITEMS[selected]()
