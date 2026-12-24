"""Dedicated Stack Overflow Developer Survey 2026 analyzer (Q1-Q22).

Uses flexible column-alias matching so it works accurately with variations of the
24-column survey schema and gracefully skips when unrelated datasets are uploaded.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from engines.data_quality_engine import HIDDEN_MISSING_TOKENS, audit_dataframe
from engines.eda_engine import parse_multi_value_column

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "response_id": ("responseid", "response_id", "respondent_id", "respondent", "id"),
    "age": ("age", "agegroup", "age_group", "age_range"),
    "country": ("country", "nation", "location"),
    "education": ("education", "edlevel", "education_level", "edu"),
    "employment": ("employment", "employmentstatus", "employment_status"),
    "remote_work": ("remotework", "remote_work", "workmode", "work_mode"),
    "work_exp": ("workexp", "work_exp", "yearscodepro", "years_exp", "experience", "professional_experience"),
    "years_code": ("yearscode", "years_code", "coding_years"),
    "role": ("role", "devtype", "jobrole", "job_role", "primaryrole", "developer_role"),
    "org_size": ("orgsize", "org_size", "companysize", "company_size"),
    "compensation": (
        "convertedcompyearly",
        "compensation",
        "salary",
        "annualsalary",
        "annual_salary",
        "compyearly",
        "salaryusd",
        "comp_total",
    ),
    "languages": (
        "languageshaveworkedwith",
        "languagehaveworkedwith",
        "languages",
        "programminglanguages",
        "programming_languages",
    ),
    "databases": (
        "databasehaveworkedwith",
        "databaseshaveworkedwith",
        "databases",
        "database",
    ),
    "ides": (
        "ides",
        "ide",
        "newcollabtoolshaveworkedwith",
        "devtools",
        "editor",
        "editors",
    ),
    "platforms": (
        "platformhaveworkedwith",
        "platformshaveworkedwith",
        "platforms",
        "cloudplatforms",
        "cloud",
    ),
    "webframes": (
        "webframehaveworkedwith",
        "webframeshaveworkedwith",
        "webframeworks",
        "frameworks",
    ),
    "ai_select": ("aiselect", "ai_select", "aiuse", "ai_use", "usesai", "uses_ai", "aiusage"),
    "ai_daily": ("aidaily", "ai_daily", "aiworkcurrentlyuse", "ai_frequency", "aifrequency"),
    "ai_tools": ("aitools", "ai_tools", "aitoolcurrentlyusing", "ai_workflow"),
    "ai_trust": ("aitrust", "ai_trust", "aiaccuracy", "ai_accuracy"),
    "ai_benefit": ("aibenefit", "ai_benefit", "aiben", "aiproductivity"),
    "job_sat": ("jobsat", "job_sat", "jobsatisfaction", "job_satisfaction", "satisfaction"),
    "learn_code": ("learncode", "learn_code", "learningmethod"),
}

CORE_CONCEPTS = {
    "role",
    "country",
    "compensation",
    "languages",
    "work_exp",
    "ai_select",
    "age",
    "education",
    "databases",
    "ides",
    "job_sat",
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def match_survey_columns(df: pd.DataFrame) -> dict[str, str]:
    """Automatically map canonical survey concepts to actual DataFrame column names."""
    norm_map = {_norm(col): str(col) for col in df.columns}
    used_cols: set[str] = set()
    matched: dict[str, str] = {}

    # Pass 1: exact normalized alias match
    for concept, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            key = _norm(alias)
            if key in norm_map and norm_map[key] not in used_cols:
                matched[concept] = norm_map[key]
                used_cols.add(norm_map[key])
                break

    # Pass 2: safe substring fallback for longer aliases (>= 5 chars)
    for concept, aliases in COLUMN_ALIASES.items():
        if concept in matched:
            continue
        for alias in aliases:
            key = _norm(alias)
            if len(key) < 5:
                continue
            hit = next(
                (col for n_col, col in norm_map.items() if key in n_col and col not in used_cols),
                None,
            )
            if hit:
                matched[concept] = hit
                used_cols.add(hit)
                break

    return matched


def detect_stackoverflow_dataset(
    df: pd.DataFrame, overrides: dict[str, str] | None = None
) -> dict[str, object]:
    """Determine whether the uploaded dataset matches Stack Overflow Survey 2026."""
    matched = match_survey_columns(df)
    if overrides:
        for concept, col in overrides.items():
            if col and col in df.columns:
                matched[concept] = col
            elif concept in matched and col == "":
                matched.pop(concept, None)

    core_hits = [c for c in CORE_CONCEPTS if c in matched]
    confidence = round(len(core_hits) / len(CORE_CONCEPTS), 2)
    is_match = len(core_hits) >= 4
    missing_core = sorted(CORE_CONCEPTS - set(core_hits))

    if is_match:
        msg = (
            f"Stack Overflow survey schema detected ({len(matched)} concepts mapped, "
            f"{len(core_hits)}/{len(CORE_CONCEPTS)} core fields matched)."
        )
    else:
        msg = (
            "This dataset does not appear to be the Stack Overflow 2026 Developer Survey "
            f"({len(core_hits)}/{len(CORE_CONCEPTS)} core survey concepts matched). "
            "All general Dashboard, Explorer, Cleaning, EDA, Visualization, Preprocessing, "
            "and Export features still work normally on this file."
        )

    return {
        "is_match": is_match,
        "confidence": confidence,
        "core_hits": len(core_hits),
        "total_core": len(CORE_CONCEPTS),
        "matched_columns": matched,
        "missing_core": missing_core,
        "message": msg,
    }


def _clean_text_series(s: pd.Series) -> pd.Series:
    cleaned = s.dropna().astype(str).str.strip()
    return cleaned[~cleaned.str.lower().isin(HIDDEN_MISSING_TOKENS)]


def _to_numeric_clean(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    cleaned = (
        s.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("€", "", regex=False)
        .str.replace("£", "", regex=False)
        .str.strip()
    )
    cleaned = cleaned.where(s.notna(), np.nan)
    cleaned = cleaned.where(~cleaned.str.lower().isin(HIDDEN_MISSING_TOKENS), np.nan)
    return pd.to_numeric(cleaned, errors="coerce")


def _vc_table(s: pd.Series, col_label: str, top_n: int = 12) -> pd.DataFrame:
    valid = _clean_text_series(s)
    if valid.empty:
        return pd.DataFrame(columns=[col_label, "Count", "Share %"])
    vc = valid.value_counts().head(top_n)
    return pd.DataFrame(
        {
            col_label: vc.index.astype(str),
            "Count": vc.values.astype(int),
            "Share %": np.round(100.0 * vc.values / len(valid), 2),
        }
    )


def _q(
    qid: str,
    category: str,
    title: str,
    status: str,
    mapped_cols: list[str],
    summary: str,
    table: pd.DataFrame | None = None,
    note: str = "",
) -> dict[str, object]:
    return {
        "id": qid,
        "category": category,
        "title": title,
        "status": status,
        "mapped_columns": mapped_cols,
        "summary": summary,
        "table": table,
        "note": note,
    }


def answer_all_questions(
    df: pd.DataFrame,
    sep: str = ";",
    overrides: dict[str, str] | None = None,
) -> list[dict[str, object]]:
    """Compute structured answers for all Q1-Q22 Stack Overflow 2026 survey questions."""
    detection = detect_stackoverflow_dataset(df, overrides=overrides)
    m: dict[str, str] = detection["matched_columns"]  # type: ignore[assignment]
    audit = audit_dataframe(df, sep=sep)
    results: list[dict[str, object]] = []

    # Q1: Dataset Overview
    id_col = m.get("response_id")
    unique_ids = int(df[id_col].nunique(dropna=True)) if id_col else None
    overview_rows = [
        {"Metric": "Total Rows", "Value": f"{len(df):,}"},
        {"Metric": "Total Columns", "Value": f"{df.shape[1]:,}"},
        {"Metric": "Memory Footprint (KB)", "Value": f"{audit['memory_kb']:,.2f}"},
        {"Metric": "Detected Survey Concepts", "Value": f"{len(m)}"},
    ]
    if id_col and unique_ids is not None:
        overview_rows.append({"Metric": f"Unique {id_col}", "Value": f"{unique_ids:,}"})
    results.append(
        _q(
            "Q1",
            "Overview & Quality",
            "Dataset Overview & Respondent Scale",
            "answered",
            [id_col] if id_col else list(df.columns[:3]),
            f"The dataset contains {len(df):,} rows and {df.shape[1]:,} columns ({audit['memory_kb']:,.1f} KB).",
            pd.DataFrame(overview_rows),
        )
    )

    # Q2: Data Quality Audit
    col_report = audit["column_report"]
    worst_cols = (
        col_report.sort_values("Missing %", ascending=False).head(8)[
            ["Column", "Missing (NaN)", "Hidden Missing", "Missing %", "IQR Outliers"]
        ]
        if isinstance(col_report, pd.DataFrame) and not col_report.empty
        else None
    )
    results.append(
        _q(
            "Q2",
            "Overview & Quality",
            "Data Quality Issues (Missing, Hidden, Duplicates)",
            "answered",
            [],
            f"Quality Score: {audit['quality_score']}/100 | NaNs: {audit['total_nulls']:,} | "
            f"Hidden missing: {audit['total_hidden_missing']:,} | Duplicates: {audit['duplicate_rows']:,}.",
            worst_cols,
        )
    )

    # Q3: Age Distribution
    if "age" in m:
        col = m["age"]
        tbl = _vc_table(df[col], "Age Group", top_n=12)
        top_msg = f"Top group: {tbl.iloc[0]['Age Group']} ({tbl.iloc[0]['Share %']}%)." if not tbl.empty else "No valid age entries."
        results.append(_q("Q3", "Demographics", "Age Distribution of Respondents", "answered", [col], top_msg, tbl))
    else:
        results.append(_q("Q3", "Demographics", "Age Distribution of Respondents", "skipped", [], "No Age column detected.", note="Map 'age' column manually if named differently."))

    # Q4: Top Countries
    if "country" in m:
        col = m["country"]
        tbl = _vc_table(df[col], "Country", top_n=15)
        n_countries = int(_clean_text_series(df[col]).nunique())
        top_msg = f"{n_countries} unique countries; top: {tbl.iloc[0]['Country']} ({tbl.iloc[0]['Share %']}%)." if not tbl.empty else "No valid country entries."
        results.append(_q("Q4", "Demographics", "Geographic Distribution (Top Countries)", "answered", [col], top_msg, tbl))
    else:
        results.append(_q("Q4", "Demographics", "Geographic Distribution (Top Countries)", "skipped", [], "No Country column detected."))

    # Q5: Education Breakdown
    if "education" in m:
        col = m["education"]
        tbl = _vc_table(df[col], "Education Level", top_n=12)
        top_msg = f"Most common: {tbl.iloc[0]['Education Level']} ({tbl.iloc[0]['Share %']}%)." if not tbl.empty else "No valid education values."
        results.append(_q("Q5", "Demographics", "Education Level Breakdown", "answered", [col], top_msg, tbl))
    else:
        results.append(_q("Q5", "Demographics", "Education Level Breakdown", "skipped", [], "No Education column detected."))

    # Q6: Employment & Remote Work
    emp_col = m.get("employment")
    rem_col = m.get("remote_work")
    if emp_col or rem_col:
        target = emp_col or rem_col
        assert target is not None
        tbl = _vc_table(df[target], target, top_n=12)
        msg = f"Top category in {target}: {tbl.iloc[0][target]} ({tbl.iloc[0]['Share %']}%)." if not tbl.empty else "No valid values."
        cols_used = [c for c in [emp_col, rem_col] if c]
        results.append(_q("Q6", "Demographics", "Employment & Work Mode Breakdown", "answered", cols_used, msg, tbl))
    else:
        results.append(_q("Q6", "Demographics", "Employment & Work Mode Breakdown", "skipped", [], "No Employment or RemoteWork column detected."))

    # Q7: Work Experience Distribution
    if "work_exp" in m:
        col = m["work_exp"]
        exp_num = _to_numeric_clean(df[col]).dropna()
        if not exp_num.empty:
            tbl = pd.DataFrame(
                [
                    {"Statistic": "Valid Responses", "Value": f"{len(exp_num):,}"},
                    {"Statistic": "Mean (Years)", "Value": f"{exp_num.mean():.2f}"},
                    {"Statistic": "Median (Years)", "Value": f"{exp_num.median():.2f}"},
                    {"Statistic": "Std Dev", "Value": f"{exp_num.std(ddof=1):.2f}" if len(exp_num) > 1 else "0.00"},
                    {"Statistic": "Min / Max", "Value": f"{exp_num.min():.1f} / {exp_num.max():.1f}"},
                ]
            )
            results.append(_q("Q7", "Experience & Roles", "Work Experience Summary", "answered", [col], f"Median experience is {exp_num.median():.1f} years (mean {exp_num.mean():.1f} yrs).", tbl))
        else:
            tbl = _vc_table(df[col], "Experience", top_n=12)
            results.append(_q("Q7", "Experience & Roles", "Work Experience Summary", "answered", [col], f"Parsed {col} as categorical groups.", tbl))
    else:
        results.append(_q("Q7", "Experience & Roles", "Work Experience Summary", "skipped", [], "No WorkExp column detected."))

    # Q8: Developer Roles
    if "role" in m:
        col = m["role"]
        sample = _clean_text_series(df[col])
        if sample.str.contains(re.escape(sep)).mean() >= 0.08 if not sample.empty else False:
            tbl = parse_multi_value_column(df[col], sep=sep, top_n=15)
            msg = f"Top role (multi-select): {tbl.iloc[0]['Item']} ({tbl.iloc[0]['% of Respondents']}% of respondents)." if not tbl.empty else "No valid roles."
        else:
            tbl = _vc_table(df[col], "Role", top_n=15)
            msg = f"Top role: {tbl.iloc[0]['Role']} ({tbl.iloc[0]['Share %']}%)." if not tbl.empty else "No valid roles."
        results.append(_q("Q8", "Experience & Roles", "Most Common Developer Roles", "answered", [col], msg, tbl))
    else:
        results.append(_q("Q8", "Experience & Roles", "Most Common Developer Roles", "skipped", [], "No Role column detected."))

    # Q9: Average Experience by Role
    if "role" in m and "work_exp" in m:
        r_col, e_col = m["role"], m["work_exp"]
        tmp = pd.DataFrame({"Role": df[r_col].astype(str).str.strip(), "Exp": _to_numeric_clean(df[e_col])})
        tmp = tmp.dropna(subset=["Exp"])
        tmp = tmp[~tmp["Role"].str.lower().isin(HIDDEN_MISSING_TOKENS)]
        if not tmp.empty:
            grp = (
                tmp.groupby("Role")["Exp"]
                .agg(Count="count", Mean_Years="mean", Median_Years="median")
                .sort_values("Count", ascending=False)
                .head(12)
                .reset_index()
            )
            grp["Mean_Years"] = grp["Mean_Years"].round(2)
            grp["Median_Years"] = grp["Median_Years"].round(2)
            top_exp = grp.sort_values("Median_Years", ascending=False).iloc[0]
            results.append(_q("Q9", "Experience & Roles", "Experience Distribution by Role", "answered", [r_col, e_col], f"Highest median experience: {top_exp['Role']} ({top_exp['Median_Years']} yrs).", grp))
        else:
            results.append(_q("Q9", "Experience & Roles", "Experience Distribution by Role", "skipped", [r_col, e_col], "Insufficient numeric experience values."))
    else:
        results.append(_q("Q9", "Experience & Roles", "Experience Distribution by Role", "skipped", [], "Requires both Role and WorkExp columns."))

    # Q10: Organization Size / Coding Years
    org_col = m.get("org_size") or m.get("years_code")
    if org_col:
        tbl = _vc_table(df[org_col], org_col, top_n=12)
        msg = f"Top bucket in {org_col}: {tbl.iloc[0][org_col]} ({tbl.iloc[0]['Share %']}%)." if not tbl.empty else "No valid entries."
        results.append(_q("Q10", "Experience & Roles", "Organization Size / Coding Tenure Profile", "answered", [org_col], msg, tbl))
    else:
        results.append(_q("Q10", "Experience & Roles", "Organization Size / Coding Tenure Profile", "skipped", [], "No OrgSize or YearsCode column detected."))

    # Q11: Salary Distribution
    comp_col = m.get("compensation")
    if comp_col:
        sal = _to_numeric_clean(df[comp_col]).dropna()
        if not sal.empty:
            q1, q3 = float(sal.quantile(0.25)), float(sal.quantile(0.75))
            iqr = q3 - q1
            outliers = int(((sal < q1 - 1.5 * iqr) | (sal > q3 + 1.5 * iqr)).sum())
            tbl = pd.DataFrame(
                [
                    {"Statistic": "Valid Salaries", "Value": f"{len(sal):,}"},
                    {"Statistic": "Mean", "Value": f"{sal.mean():,.2f}"},
                    {"Statistic": "Median", "Value": f"{sal.median():,.2f}"},
                    {"Statistic": "Q1 / Q3", "Value": f"{q1:,.2f} / {q3:,.2f}"},
                    {"Statistic": "Min / Max", "Value": f"{sal.min():,.2f} / {sal.max():,.2f}"},
                    {"Statistic": "IQR Outliers", "Value": f"{outliers:,}"},
                ]
            )
            results.append(_q("Q11", "Compensation", "Overall Compensation Distribution & Outliers", "answered", [comp_col], f"Median compensation: {sal.median():,.2f} (mean {sal.mean():,.2f}; {outliers:,} IQR outliers).", tbl))
        else:
            results.append(_q("Q11", "Compensation", "Overall Compensation Distribution & Outliers", "skipped", [comp_col], "No numeric compensation values found."))
    else:
        results.append(_q("Q11", "Compensation", "Overall Compensation Distribution & Outliers", "skipped", [], "No Compensation/Salary column detected."))

    # Q12: Salary by Role
    if comp_col and "role" in m:
        tmp = pd.DataFrame({"Role": df[m["role"]].astype(str).str.strip(), "Salary": _to_numeric_clean(df[comp_col])})
        tmp = tmp.dropna(subset=["Salary"])
        tmp = tmp[~tmp["Role"].str.lower().isin(HIDDEN_MISSING_TOKENS)]
        if not tmp.empty:
            grp = (
                tmp.groupby("Role")["Salary"]
                .agg(Count="count", Median_Salary="median", Mean_Salary="mean")
                .sort_values("Median_Salary", ascending=False)
                .head(12)
                .reset_index()
            )
            grp["Median_Salary"] = grp["Median_Salary"].round(2)
            grp["Mean_Salary"] = grp["Mean_Salary"].round(2)
            top_r = grp.iloc[0]
            results.append(_q("Q12", "Compensation", "Compensation Comparison by Role", "answered", [m["role"], comp_col], f"Highest median salary role: {top_r['Role']} ({top_r['Median_Salary']:,.2f}).", grp))
        else:
            results.append(_q("Q12", "Compensation", "Compensation Comparison by Role", "skipped", [m["role"], comp_col], "No valid overlapping records."))
    else:
        results.append(_q("Q12", "Compensation", "Compensation Comparison by Role", "skipped", [], "Requires Role and Compensation columns."))

    # Q13: Salary by Country
    if comp_col and "country" in m:
        tmp = pd.DataFrame({"Country": df[m["country"]].astype(str).str.strip(), "Salary": _to_numeric_clean(df[comp_col])})
        tmp = tmp.dropna(subset=["Salary"])
        tmp = tmp[~tmp["Country"].str.lower().isin(HIDDEN_MISSING_TOKENS)]
        if not tmp.empty:
            grp = (
                tmp.groupby("Country")["Salary"]
                .agg(Count="count", Median_Salary="median", Mean_Salary="mean")
                .sort_values("Count", ascending=False)
                .head(12)
                .sort_values("Median_Salary", ascending=False)
                .reset_index()
            )
            grp["Median_Salary"] = grp["Median_Salary"].round(2)
            grp["Mean_Salary"] = grp["Mean_Salary"].round(2)
            top_c = grp.iloc[0]
            results.append(_q("Q13", "Compensation", "Compensation Comparison by Country", "answered", [m["country"], comp_col], f"Highest median (among top countries): {top_c['Country']} ({top_c['Median_Salary']:,.2f}).", grp))
        else:
            results.append(_q("Q13", "Compensation", "Compensation Comparison by Country", "skipped", [m["country"], comp_col], "No valid overlapping records."))
    else:
        results.append(_q("Q13", "Compensation", "Compensation Comparison by Country", "skipped", [], "Requires Country and Compensation columns."))

    # Q14: Experience vs Salary Correlation
    if comp_col and "work_exp" in m:
        tmp = pd.DataFrame({"Exp": _to_numeric_clean(df[m["work_exp"]]), "Salary": _to_numeric_clean(df[comp_col])}).dropna()
        if len(tmp) >= 5:
            pearson = float(tmp["Exp"].corr(tmp["Salary"], method="pearson"))
            spearman = float(tmp["Exp"].corr(tmp["Salary"], method="spearman"))
            tbl = pd.DataFrame(
                [
                    {"Metric": "Paired Observations", "Value": f"{len(tmp):,}"},
                    {"Metric": "Pearson r", "Value": f"{pearson:.4f}"},
                    {"Metric": "Spearman rho", "Value": f"{spearman:.4f}"},
                ]
            )
            results.append(_q("Q14", "Compensation", "Relationship Between Experience & Salary", "answered", [m["work_exp"], comp_col], f"Pearson r = {pearson:.3f}, Spearman rho = {spearman:.3f} across {len(tmp):,} paired rows.", tbl))
        else:
            results.append(_q("Q14", "Compensation", "Relationship Between Experience & Salary", "skipped", [m["work_exp"], comp_col], "Fewer than 5 valid paired rows."))
    else:
        results.append(_q("Q14", "Compensation", "Relationship Between Experience & Salary", "skipped", [], "Requires WorkExp and Compensation columns."))

    # Q15: Top Programming Languages (multi-value)
    if "languages" in m:
        col = m["languages"]
        tbl = parse_multi_value_column(df[col], sep=sep, top_n=15)
        msg = f"Most popular language: {tbl.iloc[0]['Item']} ({tbl.iloc[0]['% of Respondents']}% of respondents)." if not tbl.empty else "No valid language tokens."
        results.append(_q("Q15", "Technologies", "Most Used Programming Languages", "answered", [col], msg, tbl))
    else:
        results.append(_q("Q15", "Technologies", "Most Used Programming Languages", "skipped", [], "No Languages column detected."))

    # Q16: Top Databases
    if "databases" in m:
        col = m["databases"]
        tbl = parse_multi_value_column(df[col], sep=sep, top_n=15)
        msg = f"Most popular database: {tbl.iloc[0]['Item']} ({tbl.iloc[0]['% of Respondents']}% of respondents)." if not tbl.empty else "No valid database tokens."
        results.append(_q("Q16", "Technologies", "Most Used Databases", "answered", [col], msg, tbl))
    else:
        results.append(_q("Q16", "Technologies", "Most Used Databases", "skipped", [], "No Databases column detected."))

    # Q17: Top IDEs / Developer Tools
    if "ides" in m:
        col = m["ides"]
        tbl = parse_multi_value_column(df[col], sep=sep, top_n=15)
        msg = f"Most popular IDE/tool: {tbl.iloc[0]['Item']} ({tbl.iloc[0]['% of Respondents']}% of respondents)." if not tbl.empty else "No valid IDE tokens."
        results.append(_q("Q17", "Technologies", "Most Used IDEs & Editors", "answered", [col], msg, tbl))
    else:
        results.append(_q("Q17", "Technologies", "Most Used IDEs & Editors", "skipped", [], "No IDEs column detected."))

    # Q18: Technology Stack Breadth
    tech_cols = [m[k] for k in ("languages", "databases", "ides", "platforms", "webframes") if k in m]
    if tech_cols:
        breadth_rows = []
        for col in tech_cols:
            valid = _clean_text_series(df[col])
            if valid.empty:
                continue
            counts = valid.str.split(sep).apply(
                lambda lst: sum(1 for x in lst if x.strip() and x.strip().lower() not in HIDDEN_MISSING_TOKENS)
            )
            breadth_rows.append(
                {
                    "Column": col,
                    "Respondents": int(len(counts)),
                    "Mean Tools/Dev": round(float(counts.mean()), 2),
                    "Median Tools/Dev": round(float(counts.median()), 2),
                    "Max Tools": int(counts.max()),
                }
            )
        tbl = pd.DataFrame(breadth_rows)
        msg = f"Measured average tool breadth across {len(breadth_rows)} technology column(s)."
        results.append(_q("Q18", "Technologies", "Technology Breadth per Developer", "answered", tech_cols, msg, tbl))
    else:
        results.append(_q("Q18", "Technologies", "Technology Breadth per Developer", "skipped", [], "No multi-value technology columns detected."))

    # Q19: AI Adoption Rate
    if "ai_select" in m:
        col = m["ai_select"]
        tbl = _vc_table(df[col], "AI Adoption", top_n=10)
        msg = f"Leading response: {tbl.iloc[0]['AI Adoption']} ({tbl.iloc[0]['Share %']}%)." if not tbl.empty else "No valid AI responses."
        results.append(_q("Q19", "AI Usage", "AI Adoption Among Developers", "answered", [col], msg, tbl))
    else:
        results.append(_q("Q19", "AI Usage", "AI Adoption Among Developers", "skipped", [], "No AISelect column detected."))

    # Q20: Daily AI Usage / AI Tools
    ai_detail_col = m.get("ai_daily") or m.get("ai_tools")
    if ai_detail_col:
        sample = _clean_text_series(df[ai_detail_col])
        if sample.str.contains(re.escape(sep)).mean() >= 0.08 if not sample.empty else False:
            tbl = parse_multi_value_column(df[ai_detail_col], sep=sep, top_n=12)
            msg = f"Top AI tool/workflow: {tbl.iloc[0]['Item']} ({tbl.iloc[0]['% of Respondents']}%)." if not tbl.empty else "No valid entries."
        else:
            tbl = _vc_table(df[ai_detail_col], ai_detail_col, top_n=12)
            msg = f"Top frequency/usage: {tbl.iloc[0][ai_detail_col]} ({tbl.iloc[0]['Share %']}%)." if not tbl.empty else "No valid entries."
        results.append(_q("Q20", "AI Usage", "Daily AI Workflow Usage & Tools", "answered", [ai_detail_col], msg, tbl))
    else:
        results.append(_q("Q20", "AI Usage", "Daily AI Workflow Usage & Tools", "skipped", [], "No AIDaily or AI tools column detected."))

    # Q21: AI Usage by Role
    if "ai_select" in m and "role" in m:
        tmp = pd.DataFrame(
            {
                "Role": df[m["role"]].astype(str).str.strip(),
                "AI": df[m["ai_select"]].astype(str).str.strip(),
            }
        )
        tmp = tmp[
            (~tmp["Role"].str.lower().isin(HIDDEN_MISSING_TOKENS))
            & (~tmp["AI"].str.lower().isin(HIDDEN_MISSING_TOKENS))
        ]
        if not tmp.empty:
            top_roles = tmp["Role"].value_counts().head(10).index
            ct = pd.crosstab(tmp[tmp["Role"].isin(top_roles)]["Role"], tmp["AI"], normalize="index") * 100.0
            ct = ct.round(1).reset_index()
            results.append(_q("Q21", "AI Usage", "AI Adoption Breakdown Across Top Roles (%)", "answered", [m["role"], m["ai_select"]], f"Cross-tabulated AI adoption across top {len(ct)} roles (row percentages).", ct))
        else:
            results.append(_q("Q21", "AI Usage", "AI Adoption Breakdown Across Top Roles (%)", "skipped", [m["role"], m["ai_select"]], "No valid overlapping records."))
    else:
        results.append(_q("Q21", "AI Usage", "AI Adoption Breakdown Across Top Roles (%)", "skipped", [], "Requires Role and AISelect columns."))

    # Q22: Job Satisfaction & Executive Summary
    answered_count = sum(1 for r in results if r["status"] == "answered")
    sat_col = m.get("job_sat")
    exec_rows = [
        {"Dimension": "Dataset Size", "Key Finding": f"{len(df):,} rows × {df.shape[1]:,} columns"},
        {"Dimension": "Quality Score", "Key Finding": f"{audit['quality_score']}/100 ({audit['completeness_pct']}% complete, {audit['duplicate_rows']:,} duplicates)"},
        {"Dimension": "Survey Coverage", "Key Finding": f"{answered_count + 1}/22 questions answered from mapped columns"},
    ]
    sat_msg = ""
    if sat_col:
        sat_num = _to_numeric_clean(df[sat_col]).dropna()
        if not sat_num.empty:
            sat_msg = f"Median satisfaction score: {sat_num.median():.2f} (mean {sat_num.mean():.2f}). "
            exec_rows.append({"Dimension": "Job Satisfaction", "Key Finding": sat_msg.strip()})
        else:
            sat_tbl = _vc_table(df[sat_col], "Satisfaction", top_n=5)
            if not sat_tbl.empty:
                sat_msg = f"Top satisfaction response: {sat_tbl.iloc[0]['Satisfaction']} ({sat_tbl.iloc[0]['Share %']}%). "
                exec_rows.append({"Dimension": "Job Satisfaction", "Key Finding": sat_msg.strip()})
    for qid, label in [("Q4", "Top Country"), ("Q8", "Top Role"), ("Q11", "Salary"), ("Q15", "Top Language"), ("Q19", "AI Adoption")]:
        hit = next((r for r in results if r["id"] == qid and r["status"] == "answered"), None)
        if hit:
            exec_rows.append({"Dimension": label, "Key Finding": str(hit["summary"])})

    results.append(
        _q(
            "Q22",
            "Executive Summary",
            "Job Satisfaction & Executive Summary",
            "answered",
            [sat_col] if sat_col else [],
            f"{sat_msg}Completed {answered_count + 1}/22 insights across demographics, compensation, tech stack, and AI adoption.",
            pd.DataFrame(exec_rows),
        )
    )

    return results


def insights_to_summary_df(results: list[dict[str, object]]) -> pd.DataFrame:
    """Flatten Q1-Q22 insight results into a compact report/export DataFrame."""
    return pd.DataFrame(
        [
            {
                "Question": f"{r['id']} - {r['title']}",
                "Category": r["category"],
                "Status": r["status"],
                "Mapped Columns": ", ".join(r["mapped_columns"]) if r["mapped_columns"] else "-",
                "Key Finding": r["summary"],
            }
            for r in results
        ]
    )
