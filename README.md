# Automated Data Analysis & Visualization Platform (Data Quality Studio)

A modular, dataset-independent **Python + Streamlit** web application built for **Software Quality** and exploratory data analysis workflows. Upload **any CSV or Excel file** without modifying source code — and when **`StackOverflow_Developer_Survey_2026_Dataset.xlsx`** (or any matching survey schema) is loaded, the platform automatically unlocks tailored **Q1–Q22 survey insights**.

**Tech Stack:** Python · Streamlit · Pandas · Plotly · scikit-learn · ReportLab · pytest

---

## Documentation & Presentation

- **[Project Documentation (PDF)](docs/Data%20Quality%20Studio%20Project%20Documentation.pdf)** — Full technical reference covering architecture, engines, application views, Q1–Q22 insights, setup, and automated testing.
- **[Presentation Slides (PPTX)](docs/data-quality-studio-presentation.pptx)** — Visual slide deck summarizing the problem, system design, pipeline, features, and outcomes.

---

## Key Features

- **Dataset-Independent Core** — Dynamically handles any uploaded CSV or Excel workbook; automatically selects the `Student Dataset` sheet in multi-sheet Excel workbooks.
- **English Info-Nav Banner on Every Page** — Displays a compact step indicator, breadcrumb trail, plain-English section description, and output tags at the top of each view.
- **Data Quality Audit & Hashing** — Computes **SHA-256**, **SHA-1**, and **MD5** digests, detects hidden missing placeholders (e.g., `Unknown`, `N/A`, `Prefer not to say`), counts duplicates, identifies semicolon-delimited multi-value fields, and calculates an overall **Quality Score (0–100)**.
- **Non-Destructive Data Cleaning** — Keeps the original uploaded DataFrame untouched so you can trim whitespace, normalize hidden NaNs, standardize casing, drop duplicates/columns, impute missing values, cap or remove IQR outliers, convert dtypes, review a numbered **Cleaning Log**, or reset anytime.
- **EDA & Interactive Plotly Visuals** — Generates numeric summaries (skewness, kurtosis, IQR/Z-score outliers), categorical profiling with entropy, Pearson/Spearman/Kendall correlations, multi-value field explosions, and interactive charts.
- **Leak-Free ML Preprocessing** — Uses `scikit-learn` `ColumnTransformer` pipelines fitted strictly on `X_train` and transformed onto `X_test`, with optional stratification, baseline model sanity checks (`LogisticRegression` / `Ridge`), processed CSV downloads, and serialized `.pkl` pipeline export.
- **Multi-Format Exports** — Downloads cleaned CSV (**UTF-8 BOM**), styled multi-sheet Excel audit workbook (`.xlsx`), self-contained HTML5 report, formatted PDF report (**ReportLab**), and JSON/TXT cleaning logs.
- **Stack Overflow 2026 Insights (Q1–Q22)** — Uses a flexible column-alias mapper covering Overview, Quality, Demographics, Education/Employment, Experience, Roles, Compensation, Technologies (multi-value), AI Usage, Job Satisfaction, and Executive Summary. Gracefully skips when unrelated datasets are loaded.
- **Automated Test Suite (`pytest`)** — Standalone unit tests covering all five core engines using both a synthetic Stack Overflow survey fixture and a generic sales dataset.

---

## Application Workflow

| Step | Page | Purpose |
| :---: | :--- | :--- |
| **1** | **Dashboard** | Upload CSV/Excel, view KPIs, quality score, hashes, and column audit |
| **2** | **Data Explorer** | Filter, search, sort, and inspect raw rows, schema, and multi-value tokens |
| **3** | **Data Cleaning** | Apply safe one-click or targeted fixes with a full cleaning history log |
| **4** | **EDA** | Numeric stats, categorical entropy, correlations, outliers, and multi-value splits |
| **5** | **Visualization** | Build interactive histograms, box plots, bar charts, scatter plots, and grouped visuals |
| **6** | **Preprocessing** | Run leak-free train/test split, imputation, encoding, scaling, and baseline sanity checks |
| **7** | **Export Reports** | Export CSV, multi-sheet Excel, HTML5 report, PDF summary, and cleaning logs |
| **8** | **Survey Insights (Q1–Q22)** | Answer Q1–Q22 automatically when Stack Overflow 2026 columns are detected |

---

## Project Structure

```text
so2026-data-quality-studio/
├── app.py                              # Main Streamlit entry point & navigation
├── requirements.txt                    # Python dependencies
├── pytest.ini                          # Pytest configuration
├── .gitignore
├── README.md
├── docs/                               # Documentation & presentation artifacts
│   ├── project_documentation.pdf
│   └── presentation.pdf
├── engines/                            # Core modular backend logic
│   ├── __init__.py
│   ├── data_quality_engine.py
│   ├── eda_engine.py
│   ├── preprocessing_engine.py
│   ├── export_engine.py
│   └── stackoverflow_insights.py
├── views/                              # Streamlit page views & UI components
│   ├── __init__.py
│   ├── ui_components.py
│   ├── data_upload_view.py
│   ├── eda_view.py
│   ├── preprocess_view.py
│   ├── export_view.py
│   └── stackoverflow_view.py
├── tests/                              # Offline unit tests with in-memory fixtures
│   ├── conftest.py
│   ├── test_data_quality_engine.py
│   ├── test_eda_engine.py
│   ├── test_preprocessing_engine.py
│   ├── test_export_engine.py
│   └── test_stackoverflow_insights.py
├── data/                               # Local datasets (large raw files ignored by Git)
│   └── .gitkeep
└── reports/                            # Generated HTML/PDF/Excel report outputs
    └── .gitkeep
```

---

## Dataset Note

Raw survey spreadsheets (`data/*.xlsx` and `data/*.csv`) are excluded via `.gitignore` to keep the repository lightweight. To run the tailored survey insights locally, upload `StackOverflow_Developer_Survey_2026_Dataset.xlsx` (**`Student Dataset`** sheet: 10,080 rows × 24 columns) through **1. Dashboard** — or upload any other CSV/Excel file to use the general-purpose studio.

---

## Quick Start (Windows / Git Bash / PowerShell)

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Rawan-Arby/so2026-data-quality-studio.git](https://github.com/Rawan-Arby/so2026-data-quality-studio.git)
   cd so2026-data-quality-studio
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # PowerShell:
   .venv\Scripts\Activate.ps1
   # Git Bash:
   source .venv/Scripts/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

5. **Upload a dataset:**
   Open **1. Dashboard** and upload `StackOverflow_Developer_Survey_2026_Dataset.xlsx` (or any CSV/Excel file). Multi-sheet workbooks containing `Student Dataset` select it automatically.

---

## Running Automated Tests

```bash
pytest
```

For verbose output:

```bash
pytest -v
```

All tests use standalone in-memory fixtures in `tests/conftest.py`, so `pytest` runs completely offline without requiring the external Excel dataset.

---

## Author

**Rawan Arby** — [@Rawan-Arby](https://github.com/Rawan-Arby)
