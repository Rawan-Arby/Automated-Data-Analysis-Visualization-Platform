"""View for Stack Overflow Developer Survey 2026 insights (Q1-Q22)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from engines.export_engine import dataframe_to_csv_bytes
from engines.stackoverflow_insights import (
    COLUMN_ALIASES,
    answer_all_questions,
    detect_stackoverflow_dataset,
    insights_to_summary_df,
)
from views.ui_components import render_page_nav, require_working_df


def _plot_question_table(qid: str, table: pd.DataFrame) -> None:
    import plotly.express as px

    if table is None or table.empty or len(table.columns) < 2:
        return
    if qid in {"Q1", "Q2", "Q7", "Q11", "Q14", "Q21", "Q22"}:
        return

    x_col = table.columns[0]
    y_col = None
    for candidate in ("Count", "% of Respondents", "Median_Salary", "Median_Years", "Mean Tools/Dev", "Share %"):
        if candidate in table.columns:
            y_col = candidate
            break
    if y_col is None:
        return

    plot_df = table.head(12).copy()
    plot_df = plot_df.sort_values(y_col, ascending=True)
    fig = px.bar(plot_df, x=y_col, y=x_col, orientation="h", title=f"{qid}: {y_col} by {x_col}")
    fig.update_layout(template="plotly_white", height=320, margin=dict(l=20, r=20, t=42, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render_survey_insights() -> None:
    render_page_nav("survey_q", st.session_state.get("dataset_name"))
    df = require_working_df()
    if df is None:
        return

    overrides = st.session_state.get("so_column_overrides", {})
    detection = detect_stackoverflow_dataset(df, overrides=overrides)

    if detection["is_match"]:
        st.success(str(detection["message"]))
    else:
        st.info(str(detection["message"]))

    with st.expander("Detected Column Mapping (Optional Manual Override)"):
        matched: dict[str, str] = detection["matched_columns"]  # type: ignore[assignment]
        if matched:
            st.dataframe(
                pd.DataFrame(
                    [{"Concept": k, "Mapped Column": v} for k, v in sorted(matched.items())]
                ),
                use_container_width=True,
                hide_index=True,
            )
        st.caption("If a survey column uses a custom header, override it below:")
        key_concepts = ["role", "country", "age", "education", "work_exp", "compensation", "languages", "databases", "ides", "ai_select", "ai_daily", "job_sat"]
        cols_ui = st.columns(3)
        new_overrides = dict(overrides)
        for i, concept in enumerate(key_concepts):
            options = ["(auto)"] + ["(none)"] + list(df.columns)
            current = overrides.get(concept)
            default_idx = options.index(current) if current in options else 0
            choice = cols_ui[i % 3].selectbox(
                concept, options=options, index=default_idx, key=f"so_ovr_{concept}"
            )
            if choice == "(auto)":
                new_overrides.pop(concept, None)
            elif choice == "(none)":
                new_overrides[concept] = ""
            else:
                new_overrides[concept] = choice

        if st.button("Apply Column Mapping", key="btn_so_ovr"):
            st.session_state["so_column_overrides"] = new_overrides
            st.rerun()

    if not detection["is_match"]:
        return

    sep = st.text_input("Multi-value delimiter", value=";", max_chars=3, key="so_sep") or ";"
    results = answer_all_questions(df, sep=sep, overrides=overrides)
    summary_df = insights_to_summary_df(results)

    categories = ["All"] + list(dict.fromkeys(str(r["category"]) for r in results))
    f1, f2 = st.columns([2, 1])
    chosen_cat = f1.selectbox("Filter by category", options=categories, key="so_cat_filter")
    answered = sum(1 for r in results if r["status"] == "answered")
    f2.metric("Questions Answered", f"{answered} / {len(results)}")

    st.download_button(
        "Download Q1–Q22 Summary (CSV)",
        data=dataframe_to_csv_bytes(summary_df),
        file_name="stackoverflow_2026_Q1_Q22_summary.csv",
        mime="text/csv",
    )

    for r in results:
        if chosen_cat != "All" and r["category"] != chosen_cat:
            continue
        badge = "✅" if r["status"] == "answered" else "⏭️"
        with st.expander(f"{badge} {r['id']} — {r['title']} ({r['category']})", expanded=(r["id"] in {"Q1", "Q2", "Q22"})):
            st.markdown(f"**Key Finding:** {r['summary']}")
            if r["mapped_columns"]:
                st.caption("Mapped columns: " + ", ".join(f"`{c}`" for c in r["mapped_columns"]))
            if r["note"]:
                st.caption(str(r["note"]))
            tbl = r.get("table")
            if isinstance(tbl, pd.DataFrame) and not tbl.empty:
                st.dataframe(tbl, use_container_width=True, hide_index=True)
                _plot_question_table(str(r["id"]), tbl)
