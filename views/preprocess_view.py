"""View for leak-free scikit-learn preprocessing pipeline."""

from __future__ import annotations

import streamlit as st

from engines.export_engine import dataframe_to_csv_bytes
from engines.preprocessing_engine import (
    evaluate_baseline_model,
    run_preprocessing_pipeline,
    serialize_pipeline_pickle,
)
from views.ui_components import render_page_nav, require_working_df


def render_preprocessing() -> None:
    render_page_nav("preprocessing", st.session_state.get("dataset_name"))
    df = require_working_df()
    if df is None:
        return

    c1, c2 = st.columns(2)
    target_choice = c1.selectbox(
        "Target column (optional — choose '(none)' for unsupervised mode)",
        options=["(none)"] + list(df.columns),
        key="pp_target",
    )
    target_col = None if target_choice == "(none)" else target_choice
    avail_features = [c for c in df.columns if c != target_col]

    selected_features = c2.multiselect(
        "Feature columns",
        options=avail_features,
        default=avail_features,
        key="pp_features",
    )

    p1, p2, p3, p4 = st.columns(4)
    test_size = p1.slider("Test split ratio", 0.1, 0.4, 0.2, 0.05, key="pp_test_size")
    random_state = int(p2.number_input("Random seed", value=42, step=1, key="pp_seed"))
    stratify = p3.checkbox("Stratify target (if valid)", value=True, key="pp_strat")
    max_card = int(p4.number_input("Max One-Hot cardinality", min_value=5, max_value=200, value=30, key="pp_max_card"))

    s1, s2, s3, s4 = st.columns(4)
    num_imp = s1.selectbox("Numeric imputer", ["median", "mean", "most_frequent"], key="pp_num_imp")
    cat_imp = s2.selectbox("Categorical imputer", ["most_frequent", "constant"], key="pp_cat_imp")
    scaler = s3.selectbox("Numeric scaler", ["standard", "minmax", "robust", "none"], key="pp_scaler")
    encoder = s4.selectbox("Categorical encoder", ["onehot", "ordinal", "none"], key="pp_encoder")

    if st.button("Run Leak-Free Preprocessing Pipeline", type="primary", key="btn_run_pp"):
        try:
            res = run_preprocessing_pipeline(
                df,
                target_col=target_col,
                feature_cols=selected_features,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify,
                numeric_imputer=num_imp,
                categorical_imputer=cat_imp,
                scaler=scaler,
                encoder=encoder,
                max_onehot_cardinality=max_card,
            )
            st.session_state["preprocess_result"] = res
            st.success("Leak-free preprocessing completed (fitted strictly on X_train).")
        except Exception as exc:
            st.error(f"Preprocessing error: {exc}")

    res = st.session_state.get("preprocess_result")
    if res is None:
        st.info("Configure your options above and click **Run Leak-Free Preprocessing Pipeline**.")
        return

    summary = res["summary"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Train Rows", f"{summary['train_rows']:,}")
    m2.metric("Test Rows", f"{summary['test_rows']:,}")
    m3.metric("Features In → Out", f"{summary['features_in']} → {summary['features_out']}")
    m4.metric("Stratified", "Yes" if summary["stratified"] else "No")

    if summary["dropped_cols"]:
        st.warning(
            "Skipped empty/datetime/high-cardinality columns: "
            + ", ".join(summary["dropped_cols"])
        )

    st.subheader("Missing Values Before vs After")
    st.dataframe(res["before_after_nulls"], use_container_width=True, hide_index=True)

    tab_tr, tab_te, tab_chk = st.tabs(["X_train Preview", "X_test Preview", "Baseline Sanity Check"])
    with tab_tr:
        st.dataframe(res["X_train_processed"].head(25), use_container_width=True)
    with tab_te:
        st.dataframe(res["X_test_processed"].head(25), use_container_width=True)
    with tab_chk:
        if st.button("Run Quick Baseline Model Check", key="btn_baseline"):
            chk = evaluate_baseline_model(res)
            if chk["status"] == "ok":
                st.success(f"{chk['task']} check passed using `{chk['model']}`.")
                st.json(chk["metrics"])
            else:
                st.info(chk["reason"])

    st.subheader("Download Processed Outputs")
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download X_train (CSV)",
        data=dataframe_to_csv_bytes(res["X_train_processed"]),
        file_name="X_train_processed.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Download X_test (CSV)",
        data=dataframe_to_csv_bytes(res["X_test_processed"]),
        file_name="X_test_processed.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d3.download_button(
        "Download Fitted Pipeline (.pkl)",
        data=serialize_pipeline_pickle(res["pipeline"]),
        file_name="preprocessing_pipeline.pkl",
        mime="application/octet-stream",
        use_container_width=True,
    )
