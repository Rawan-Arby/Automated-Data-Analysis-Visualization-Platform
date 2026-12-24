"""Multi-format export engine (CSV, styled Excel, HTML5 report, ReportLab PDF, logs)."""

from __future__ import annotations

import html
import io
import json
from datetime import datetime
from xml.sax.saxutils import escape as xml_escape

import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export a DataFrame to UTF-8 BOM CSV bytes for clean Excel compatibility."""
    return df.to_csv(index=False).encode("utf-8-sig")


def cleaning_log_to_text(cleaning_log: list[str], dataset_name: str = "Dataset") -> str:
    """Format the cleaning action history as a readable plain-text log."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"Data Quality Studio - Cleaning History Log",
        f"Dataset: {dataset_name}",
        f"Generated: {ts}",
        "-" * 60,
    ]
    if not cleaning_log:
        lines.append("No cleaning actions were recorded.")
    else:
        for i, entry in enumerate(cleaning_log, start=1):
            lines.append(f"{i}. {entry}")
    return "\n".join(lines) + "\n"


def cleaning_log_to_json_bytes(
    cleaning_log: list[str],
    dataset_name: str = "Dataset",
    file_hash: str = "N/A",
    audit_report: dict[str, object] | None = None,
) -> bytes:
    """Export metadata and cleaning actions as structured JSON bytes."""
    payload = {
        "dataset_name": dataset_name,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sha256": file_hash,
        "quality_score": audit_report.get("quality_score") if audit_report else None,
        "rows": audit_report.get("rows") if audit_report else None,
        "columns": audit_report.get("columns") if audit_report else None,
        "cleaning_actions": cleaning_log,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def _strip_tz_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64tz_dtype(out[col]):
            out[col] = out[col].dt.tz_localize(None)
    return out


def _style_header_and_widths(ws, max_width: int = 40) -> None:
    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    thin_side = Side(style="thin", color="D1D5DB")
    border = Border(bottom=thin_side, top=thin_side, left=thin_side, right=thin_side)

    for col_idx in range(1, ws.max_column + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

        header_len = len(str(cell.value or ""))
        sample_max = header_len
        for row_idx in range(2, min(ws.max_row + 1, 52)):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                sample_max = max(sample_max, min(len(str(val)), max_width))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(sample_max + 4, 12), max_width)

    ws.freeze_panes = "A2"
    if ws.max_column >= 1 and ws.max_row >= 1:
        ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"
    ws.row_dimensions[1].height = 24


def dataframe_to_excel_bytes(
    df: pd.DataFrame,
    audit_report: dict[str, object] | None = None,
    cleaning_log: list[str] | None = None,
    numeric_summary: pd.DataFrame | None = None,
    dataset_name: str = "Dataset",
) -> bytes:
    """Export cleaned dataset and quality audit tabs into a styled Excel workbook."""
    buf = io.BytesIO()
    clean_df = _strip_tz_for_excel(df)

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        clean_df.to_excel(writer, sheet_name="Cleaned Data", index=False)
        _style_header_and_widths(writer.sheets["Cleaned Data"])

        if audit_report is not None:
            summary_rows = pd.DataFrame(
                [
                    {"Metric": "Dataset", "Value": dataset_name},
                    {"Metric": "Rows", "Value": audit_report.get("rows", len(df))},
                    {"Metric": "Columns", "Value": audit_report.get("columns", df.shape[1])},
                    {"Metric": "Completeness (%)", "Value": audit_report.get("completeness_pct", "N/A")},
                    {"Metric": "Missing Cells (incl. Hidden)", "Value": audit_report.get("total_missing_effective", "N/A")},
                    {"Metric": "Duplicate Rows", "Value": audit_report.get("duplicate_rows", "N/A")},
                    {"Metric": "IQR Outliers (Total)", "Value": audit_report.get("total_iqr_outliers", "N/A")},
                    {"Metric": "Quality Score (/100)", "Value": audit_report.get("quality_score", "N/A")},
                    {"Metric": "Export Timestamp", "Value": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
                ]
            )
            summary_rows.to_excel(writer, sheet_name="Quality Summary", index=False)
            _style_header_and_widths(writer.sheets["Quality Summary"], max_width=45)

            col_report = audit_report.get("column_report")
            if isinstance(col_report, pd.DataFrame) and not col_report.empty:
                col_report.to_excel(writer, sheet_name="Column Audit", index=False)
                _style_header_and_widths(writer.sheets["Column Audit"])

        if numeric_summary is not None and not numeric_summary.empty:
            numeric_summary.to_excel(writer, sheet_name="Numeric EDA", index=False)
            _style_header_and_widths(writer.sheets["Numeric EDA"])

        log_rows = (
            [{"Step": i, "Action": entry} for i, entry in enumerate(cleaning_log, start=1)]
            if cleaning_log
            else [{"Step": 1, "Action": "No cleaning actions recorded."}]
        )
        pd.DataFrame(log_rows).to_excel(writer, sheet_name="Cleaning Log", index=False)
        _style_header_and_widths(writer.sheets["Cleaning Log"], max_width=75)

    return buf.getvalue()


def _df_to_safe_html_table(df: pd.DataFrame, max_rows: int = 100) -> str:
    if df is None or df.empty:
        return "<p class='muted'>No records available.</p>"
    sub = df.head(max_rows)
    header_cells = "".join(f"<th>{html.escape(str(c))}</th>" for c in sub.columns)
    body_rows = []
    for _, row in sub.iterrows():
        cells = "".join(
            f"<td>{html.escape('' if pd.isna(v) else str(v))}</td>" for v in row
        )
        body_rows.append(f"<tr>{cells}</tr>")
    note = (
        f"<p class='muted'>Showing first {max_rows} of {len(df)} rows.</p>"
        if len(df) > max_rows
        else ""
    )
    return (
        "<div class='table-wrap'><table><thead><tr>"
        + header_cells
        + "</tr></thead><tbody>"
        + "".join(body_rows)
        + "</tbody></table></div>"
        + note
    )


def generate_html_report(
    df: pd.DataFrame,
    dataset_name: str,
    audit_report: dict[str, object],
    cleaning_log: list[str],
    file_hash: str = "N/A",
    numeric_summary: pd.DataFrame | None = None,
    insights_summary: pd.DataFrame | None = None,
) -> str:
    """Generate a self-contained, XSS-safe HTML5 data quality and EDA report."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    score = float(audit_report.get("quality_score", 0.0))
    score_color = "#15803d" if score >= 85 else ("#b45309" if score >= 65 else "#b91c1c")

    log_html = (
        "<ol>"
        + "".join(f"<li>{html.escape(entry)}</li>" for entry in cleaning_log)
        + "</ol>"
        if cleaning_log
        else "<p class='muted'>No cleaning actions applied yet.</p>"
    )

    numeric_section = ""
    if numeric_summary is not None and not numeric_summary.empty:
        numeric_section = (
            "<section><h2>Numeric Summary (EDA)</h2>"
            + _df_to_safe_html_table(numeric_summary, max_rows=50)
            + "</section>"
        )

    insights_section = ""
    if insights_summary is not None and not insights_summary.empty:
        insights_section = (
            "<section><h2>Survey Insights Summary (Q1–Q22)</h2>"
            + _df_to_safe_html_table(insights_summary, max_rows=30)
            + "</section>"
        )

    col_report = audit_report.get("column_report")
    col_table_html = (
        _df_to_safe_html_table(col_report, max_rows=80)
        if isinstance(col_report, pd.DataFrame)
        else "<p class='muted'>Column audit unavailable.</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Data Quality Report - {html.escape(dataset_name)}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #1e293b;
      background: #f8fafc;
      margin: 0;
      padding: 28px;
      line-height: 1.5;
    }}
    .container {{
      max-width: 1120px;
      margin: 0 auto;
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 32px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}
    header {{
      border-bottom: 3px solid #1e3a5f;
      padding-bottom: 16px;
      margin-bottom: 24px;
    }}
    h1 {{ margin: 0 0 6px 0; font-size: 1.75rem; color: #0f172a; }}
    h2 {{ margin: 28px 0 12px 0; font-size: 1.2rem; color: #1e3a5f; border-left: 4px solid #2563eb; padding-left: 10px; }}
    .meta {{ color: #475569; font-size: 0.9rem; }}
    .hash {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.82rem; background: #f1f5f9; padding: 3px 8px; border-radius: 6px; word-break: break-all; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 18px 0; }}
    .kpi {{ border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; background: #f8fafc; }}
    .kpi .label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; }}
    .kpi .value {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: #0f172a; }}
    .score-val {{ color: {score_color} !important; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 8px; }}
    th {{ background: #1e3a5f; color: #ffffff; text-align: left; padding: 9px 10px; font-weight: 600; }}
    td {{ border-bottom: 1px solid #e2e8f0; padding: 8px 10px; }}
    tr:nth-child(even) td {{ background: #f8fafc; }}
    .muted {{ color: #64748b; font-size: 0.88rem; }}
    footer {{ margin-top: 32px; padding-top: 12px; border-top: 1px solid #e2e8f0; font-size: 0.82rem; color: #64748b; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Automated Data Quality &amp; EDA Report</h1>
      <div class="meta">
        <strong>Dataset:</strong> {html.escape(dataset_name)} &nbsp;|&nbsp;
        <strong>Generated:</strong> {html.escape(ts)}
      </div>
      <div class="meta" style="margin-top:6px;">
        <strong>SHA-256:</strong> <span class="hash">{html.escape(str(file_hash))}</span>
      </div>
    </header>

    <section>
      <h2>Executive KPI Overview</h2>
      <div class="kpi-grid">
        <div class="kpi"><div class="label">Quality Score</div><div class="value score-val">{score:.2f} / 100</div></div>
        <div class="kpi"><div class="label">Rows</div><div class="value">{int(audit_report.get("rows", len(df))):,}</div></div>
        <div class="kpi"><div class="label">Columns</div><div class="value">{int(audit_report.get("columns", df.shape[1])):,}</div></div>
        <div class="kpi"><div class="label">Completeness</div><div class="value">{audit_report.get("completeness_pct", 0)}%</div></div>
        <div class="kpi"><div class="label">Effective Missing</div><div class="value">{int(audit_report.get("total_missing_effective", 0)):,}</div></div>
        <div class="kpi"><div class="label">Duplicate Rows</div><div class="value">{int(audit_report.get("duplicate_rows", 0)):,}</div></div>
      </div>
    </section>

    <section>
      <h2>Column Quality Audit</h2>
      {col_table_html}
    </section>

    {numeric_section}

    <section>
      <h2>Cleaning History Log</h2>
      {log_html}
    </section>

    {insights_section}

    <footer>
      Generated by Automated Data Analysis &amp; Visualization Platform (Data Quality Studio).
    </footer>
  </div>
</body>
</html>
"""


def _df_to_rl_table(df: pd.DataFrame, max_rows: int, col_widths: list[float], body_style, header_style):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle

    sub = df.head(max_rows)
    data = [[Paragraph(xml_escape(str(c)), header_style) for c in sub.columns]]
    for _, row in sub.iterrows():
        data.append(
            [
                Paragraph(xml_escape("" if pd.isna(v) else str(v)[:140]), body_style)
                for v in row
            ]
        )

    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def generate_pdf_report(
    df: pd.DataFrame,
    dataset_name: str,
    audit_report: dict[str, object],
    cleaning_log: list[str],
    file_hash: str = "N/A",
    numeric_summary: pd.DataFrame | None = None,
    insights_summary: pd.DataFrame | None = None,
) -> bytes:
    """Generate a formatted multi-section PDF report using pure-Python ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=landscape(letter),
        leftMargin=0.5 * inch,
        rightMargin=0.5 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.5 * inch,
        title=f"Data Quality Report - {dataset_name}",
    )
    usable_width = landscape(letter)[0] - 1.0 * inch

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontSize=19,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#1E3A5F"),
        spaceBefore=12,
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "MetaText",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "BodyCell", parent=styles["Normal"], fontSize=7.4, leading=9.5
    )
    header_style = ParagraphStyle(
        "HeaderCell",
        parent=styles["Normal"],
        fontSize=7.6,
        leading=9.5,
        textColor=colors.white,
        fontName="Helvetica-Bold",
    )

    story = []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph("Automated Data Quality &amp; EDA Report", title_style))
    story.append(
        Paragraph(
            f"<b>Dataset:</b> {xml_escape(dataset_name)} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Generated:</b> {xml_escape(ts)}",
            meta_style,
        )
    )
    story.append(
        Paragraph(f"<b>SHA-256:</b> {xml_escape(str(file_hash))}", meta_style)
    )
    story.append(Spacer(1, 10))

    # KPI bar
    kpis = [
        ("Quality Score", f"{float(audit_report.get('quality_score', 0.0)):.2f} / 100"),
        ("Rows", f"{int(audit_report.get('rows', len(df))):,}"),
        ("Columns", f"{int(audit_report.get('columns', df.shape[1])):,}"),
        ("Completeness", f"{audit_report.get('completeness_pct', 0)}%"),
        ("Effective Missing", f"{int(audit_report.get('total_missing_effective', 0)):,}"),
        ("Duplicates", f"{int(audit_report.get('duplicate_rows', 0)):,}"),
    ]
    kpi_data = [
        [Paragraph(f"<b>{xml_escape(label)}</b>", meta_style) for label, _ in kpis],
        [
            Paragraph(
                f"<b>{xml_escape(val)}</b>",
                ParagraphStyle(
                    "KPIVal",
                    parent=styles["Normal"],
                    fontSize=12,
                    textColor=colors.HexColor("#1E3A5F"),
                ),
            )
            for _, val in kpis
        ],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[usable_width / len(kpis)] * len(kpis))
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(kpi_tbl)

    # Column Audit Table
    col_report = audit_report.get("column_report")
    if isinstance(col_report, pd.DataFrame) and not col_report.empty:
        story.append(Paragraph("Column Quality Audit", h2_style))
        n_c = len(col_report.columns)
        widths = [usable_width * 0.28] + [usable_width * 0.72 / max(n_c - 1, 1)] * max(n_c - 1, 0)
        story.append(_df_to_rl_table(col_report, max_rows=45, col_widths=widths, body_style=body_style, header_style=header_style))
        if len(col_report) > 45:
            story.append(Paragraph(f"Showing first 45 of {len(col_report)} columns.", meta_style))

    # Numeric Summary Table
    if numeric_summary is not None and not numeric_summary.empty:
        story.append(Paragraph("Numeric Summary (EDA)", h2_style))
        keep_cols = [c for c in ["Column", "Count", "Missing", "Mean", "Median", "Std", "Min", "Max", "Skewness", "IQR Outliers"] if c in numeric_summary.columns]
        num_sub = numeric_summary[keep_cols]
        widths = [usable_width * 0.20] + [usable_width * 0.80 / max(len(keep_cols) - 1, 1)] * max(len(keep_cols) - 1, 0)
        story.append(_df_to_rl_table(num_sub, max_rows=30, col_widths=widths, body_style=body_style, header_style=header_style))

    # Cleaning History Log
    story.append(Paragraph("Cleaning History Log", h2_style))
    if not cleaning_log:
        story.append(Paragraph("No cleaning actions were applied yet.", meta_style))
    else:
        for i, entry in enumerate(cleaning_log[:50], start=1):
            story.append(
                Paragraph(
                    f"<b>{i}.</b> {xml_escape(str(entry))}",
                    ParagraphStyle("LogItem", parent=styles["Normal"], fontSize=8.5, leading=11, spaceAfter=2),
                )
            )

    # Optional Q1-Q22 Executive Summary
    if insights_summary is not None and not insights_summary.empty:
        story.append(Paragraph("Survey Insights Summary (Q1–Q22)", h2_style))
        cols = [c for c in ["Question", "Category", "Status", "Key Finding"] if c in insights_summary.columns]
        if cols:
            ins_sub = insights_summary[cols]
            if len(cols) == 4:
                widths = [usable_width * 0.20, usable_width * 0.14, usable_width * 0.09, usable_width * 0.57]
            else:
                widths = [usable_width / len(cols)] * len(cols)
            story.append(_df_to_rl_table(ins_sub, max_rows=25, col_widths=widths, body_style=body_style, header_style=header_style))

    doc.build(story)
    return buf.getvalue()
