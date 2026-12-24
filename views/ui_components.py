"""Reusable English info-nav banner and UI guards for all Streamlit pages."""

from __future__ import annotations

import html

import streamlit as st

PIPELINE_ORDER: list[tuple[str, str]] = [
    ("dashboard", "Dashboard"),
    ("explorer", "Explorer"),
    ("cleaning", "Cleaning"),
    ("eda", "EDA"),
    ("visualization", "Visuals"),
    ("preprocessing", "Preprocess"),
    ("export", "Export"),
    ("survey_q", "Q1–Q22"),
]

PAGE_META: dict[str, dict[str, object]] = {
    "dashboard": {
        "title": "Dashboard & Data Upload",
        "description": (
            "Upload any CSV or Excel file to inspect its size, quality score, "
            "multi-value columns, and cryptographic file hashes before starting your analysis."
        ),
        "outputs": ["Row & Column KPIs", "Quality Score", "Hash Calculator"],
    },
    "explorer": {
        "title": "Data Explorer",
        "description": (
            "Browse raw rows, search and sort values, and check column data types, "
            "unique counts, hidden missing labels, and semicolon-separated tokens."
        ),
        "outputs": ["Live Table", "Search & Sort", "Schema Audit"],
    },
    "cleaning": {
        "title": "Data Cleaning Studio",
        "description": (
            "Fix data quality issues safely by normalizing hidden missing text, trimming whitespace, "
            "imputing values, handling outliers, and removing duplicates with a full action log."
        ),
        "outputs": ["Safe Fixes", "Outlier Handling", "Cleaning Log"],
    },
    "eda": {
        "title": "Exploratory Data Analysis (EDA)",
        "description": (
            "Summarize numeric and categorical columns to spot trends, skew, entropy, "
            "outliers, correlations, and multi-value field frequencies."
        ),
        "outputs": ["Summary Stats", "Correlations", "Multi-Value Parser"],
    },
    "visualization": {
        "title": "Interactive Visualization",
        "description": (
            "Build interactive Plotly charts to compare distributions, top categories, "
            "group aggregations, and multi-value fields without writing code."
        ),
        "outputs": ["Hist & Box Plots", "Bar & Scatter", "Group Charts"],
    },
    "preprocessing": {
        "title": "Preprocessing Pipeline",
        "description": (
            "Prepare your cleaned data for machine learning with leak-free train/test "
            "splitting, missing-value imputation, encoding, scaling, and a baseline sanity check."
        ),
        "outputs": ["Train/Test Split", "Leak-Free Pipeline", "PKL & CSV Export"],
    },
    "export": {
        "title": "Export & Quality Reports",
        "description": (
            "Download your cleaned dataset and generate shareable audit reports in CSV, "
            "multi-sheet Excel, HTML5, PDF, and log formats."
        ),
        "outputs": ["CSV & Excel", "HTML5 Report", "PDF Summary"],
    },
    "survey_q": {
        "title": "Stack Overflow 2026 Insights (Q1–Q22)",
        "description": (
            "Answer all 22 predefined survey questions automatically when Stack Overflow 2026 "
            "columns are detected, or show a friendly notice for unrelated datasets."
        ),
        "outputs": ["Q1–Q22 Answers", "Column Mapping", "Executive Summary"],
    },
}


def render_page_nav(page_key: str, dataset_name: str | None = None) -> None:
    """Render a compact English info-nav banner explaining what the current page does."""
    meta = PAGE_META[page_key]
    step_idx = next(
        i for i, (key, _) in enumerate(PIPELINE_ORDER, start=1) if key == page_key
    )
    total_steps = len(PIPELINE_ORDER)

    crumbs: list[str] = []
    for key, label in PIPELINE_ORDER:
        safe_label = html.escape(label)
        if key == page_key:
            crumbs.append(
                f'<span style="font-weight:700; color:#2563eb; '
                f'text-decoration:underline; text-underline-offset:3px;">{safe_label}</span>'
            )
        else:
            crumbs.append(f'<span style="opacity:0.65;">{safe_label}</span>')
    breadcrumb_html = ' <span style="opacity:0.4;">›</span> '.join(crumbs)

    tags_html = "".join(
        f'<span style="display:inline-block; font-size:0.74rem; padding:2px 8px; '
        f'margin:4px 6px 0 0; border-radius:999px; '
        f'background:rgba(37,99,235,0.12); color:#2563eb; font-weight:600;">'
        f"{html.escape(str(tag))}</span>"
        for tag in meta["outputs"]  # type: ignore[index]
    )

    dataset_badge = ""
    if dataset_name:
        dataset_badge = (
            f'<span style="font-size:0.75rem; opacity:0.8;">'
            f"Active file: <strong>{html.escape(dataset_name)}</strong></span>"
        )

    banner_html = f"""
    <div style="
        border: 1px solid rgba(37, 99, 235, 0.25);
        border-left: 4px solid #2563eb;
        border-radius: 10px;
        background: rgba(37, 99, 235, 0.05);
        padding: 12px 16px;
        margin-bottom: 18px;
    ">
        <div style="display:flex; justify-content:space-between; align-items:center;
                    flex-wrap:wrap; gap:6px; margin-bottom:6px; font-size:0.76rem;">
            <div>
                <span style="font-weight:700; letter-spacing:0.04em; color:#2563eb;">
                    STEP {step_idx} OF {total_steps}
                </span>
                <span style="opacity:0.4; margin:0 6px;">|</span>
                {breadcrumb_html}
            </div>
            {dataset_badge}
        </div>
        <div style="font-size:1.12rem; font-weight:700; margin-bottom:4px;">
            {html.escape(str(meta["title"]))}
        </div>
        <div style="font-size:0.9rem; opacity:0.88; line-height:1.45;">
            {html.escape(str(meta["description"]))}
        </div>
        <div style="margin-top:4px;">{tags_html}</div>
    </div>
    """
    st.markdown(banner_html, unsafe_allow_html=True)


def require_working_df():
    """Return active working DataFrame or display a warning banner and return None."""
    df = st.session_state.get("working_df")
    if df is None:
        st.warning("No dataset loaded yet. Go to **1. Dashboard** to upload a CSV or Excel file first.")
        return None
    return df
