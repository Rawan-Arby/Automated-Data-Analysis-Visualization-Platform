from __future__ import annotations

from engines.preprocessing_engine import (
    evaluate_baseline_model,
    run_preprocessing_pipeline,
    serialize_pipeline_pickle,
)


def test_supervised_classification_pipeline(sample_so_df):
    res = run_preprocessing_pipeline(
        sample_so_df,
        target_col="AISelect",
        feature_cols=["Age", "Country", "WorkExp", "Role", "JobSat"],
        test_size=0.25,
        random_state=42,
        stratify=True,
        scaler="standard",
        encoder="onehot",
    )
    assert res["summary"]["leak_free"] is True
    assert res["X_train_processed"].isna().sum().sum() == 0
    assert res["X_test_processed"].isna().sum().sum() == 0
    assert list(res["X_train_processed"].columns) == list(res["X_test_processed"].columns)

    chk = evaluate_baseline_model(res)
    assert chk["status"] == "ok"
    assert chk["task"] == "Classification"

    pkl_bytes = serialize_pipeline_pickle(res["pipeline"])
    assert len(pkl_bytes) > 100


def test_unsupervised_generic_dataset(generic_sales_df):
    res = run_preprocessing_pipeline(
        generic_sales_df,
        target_col=None,
        test_size=0.2,
        encoder="ordinal",
        scaler="minmax",
    )
    assert res["y_train"] is None
    assert res["X_train_processed"].shape[0] == 16
    assert res["X_test_processed"].shape[0] == 4
    chk = evaluate_baseline_model(res)
    assert chk["status"] == "skipped"
