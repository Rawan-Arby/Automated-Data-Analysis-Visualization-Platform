# Automated Data Analysis & Visualization Platform (Data Quality Studio)

A modular, dataset-independent **Python + Streamlit** web application built for **Software Quality** and exploratory data workflows. Upload **any CSV or Excel file** without modifying source code — and when **`StackOverflow_Developer_Survey_2026_Dataset.xlsx`** (or any matching survey schema) is loaded, the platform automatically unlocks tailored **Q1–Q22 survey insights**.

## Features

- **English Info-Nav Banner on Every Page** — A clean, compact step indicator, breadcrumb trail, plain-English description, and output tags displayed at the top of every section.
- **Dataset-Independent Core** — Works dynamically on any CSV/XLSX dataset; detects `Student Dataset` automatically for multi-sheet Excel workbooks.
- **Data Quality & Hash Calculator** — Calculates SHA-256, SHA-1, and MD5 digests, flags hidden missing placeholders (e.g., `Unknown`, `N/A`, `Prefer not to say`), counts duplicates, detects semicolon-delimited multi-value fields, and computes an overall Quality Score (0–100).
- **Safe Non-Destructive Cleaning** — Preserves the original uploaded DataFrame so you can trim whitespace, normalize hidden NaNs, standardize casing, drop duplicates/columns, impute missing values, cap/remove IQR outliers, convert dtypes, review a numbered Cleaning Log, or reset anytime.
- **EDA & Interactive Plotly Visuals** — Numeric summaries (skewness, kurtosis, IQR/Z-score outliers), categorical profiling with entropy, Pearson/Spearman/Kendall correlations, multi-value field explosions, and interactive charts.
- **Leak-Free ML Preprocessing** — `scikit-learn` `ColumnTransformer` pipelines fitted strictly on `X_train` and transformed onto `X_test`, optional stratification, baseline sanity check (LogisticRegression / Ridge), processed CSV downloads, and serialized `.pkl` pipeline export.
- **Multi-Format Exports** — Download cleaned CSV (UTF-8 BOM), styled multi-sheet Excel audit workbook (`.xlsx`), self-contained HTML5 report, formatted PDF report (via ReportLab), and JSON/TXT cleaning log.
- **Stack Overflow 2026 Insights (Q1–Q22)** — Flexible column-alias mapper covering Overview, Quality, Demographics, Education/Employment, Experience, Roles, Compensation, Technologies (multi-value), AI Usage, Job Satisfaction, and Executive Summary. Gracefully skips when unrelated datasets are loaded.
- **Automated Test Suite (`pytest`)** — Standalone unit tests covering all five engines on both a synthetic Stack Overflow survey fixture and a generic sales dataset.

## Project Structure

```text
so2026-data-quality-studio/
├── app.py
├── requirements.txt
├── pytest.ini
├── .gitignore
├── README.md
├── engines/
│   ├── __init__.py
│   ├── data_quality_engine.py
│   ├── eda_engine.py
│   ├── preprocessing_engine.py
│   ├── export_engine.py
│   └── stackoverflow_insights.py
├── views/
│   ├── __init__.py
│   ├── ui_components.py
│   ├── data_upload_view.py
│   ├── eda_view.py
│   ├── preprocess_view.py
│   ├── export_view.py
│   └── stackoverflow_view.py
├── tests/
│   ├── conftest.py
│   ├── test_data_quality_engine.py
│   ├── test_eda_engine.py
│   ├── test_preprocessing_engine.py
│   ├── test_export_engine.py
│   └── test_stackoverflow_insights.py
├── data/
│   └── .gitkeep
└── reports/
    └── .gitkeep
```

## Quick Start (Windows / Git Bash / PowerShell)

1. **Create and activate a virtual environment (optional but recommended):**
   ```bash
   python -m venv .venv
   # PowerShell:
   .venv\Scripts\Activate.ps1
   # Git Bash:
   source .venv/Scripts/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

4. **Upload your dataset:**
   Open **1. Dashboard** and upload `StackOverflow_Developer_Survey_2026_Dataset.xlsx` (or any CSV/Excel file). Multi-sheet workbooks containing `Student Dataset` select it automatically.

## Running Automated Tests

```bash
pytest
```

All tests use standalone in-memory fixtures in `tests/conftest.py`, so `pytest` runs offline without needing the external Excel file.

## Application Pages

| Step | Page | Purpose |
| --- | --- | --- |
| 1 | Dashboard | Upload CSV/Excel, view KPIs, quality score, hashes, and column audit |
| 2 | Data Explorer | Filter, search, sort, inspect raw rows, schema, and multi-value tokens |
| 3 | Data Cleaning | Apply safe one-click or targeted fixes with a full cleaning history log |
| 4 | EDA | Numeric stats, categorical entropy, correlations, outliers, multi-value splits |
| 5 | Visualization | Build interactive histograms, box plots, bars, scatter, and group charts |
| 6 | Preprocessing | Run leak-free train/test split, imputation, encoding, scaling, and baseline check |
| 7 | Export Reports | Export CSV, multi-sheet Excel, HTML5 report, PDF summary, and logs |
| 8 | Survey Insights (Q1–Q22) | Answer Q1–Q22 when Stack Overflow 2026 columns are detected |
