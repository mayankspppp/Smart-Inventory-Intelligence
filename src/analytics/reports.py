"""In-memory Excel and PDF report generation."""

from io import BytesIO

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    Paragraph,
)
from reportlab.lib.styles import getSampleStyleSheet


def excel_report(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Build a multi-sheet Excel workbook in memory."""
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
    return output.getvalue()


def pdf_report(title: str, frame: pd.DataFrame) -> bytes:
    """Build a compact PDF table report in memory."""
    output = BytesIO()
    document = SimpleDocTemplate(output, pagesize=landscape(letter))
    styles = getSampleStyleSheet()
    elements = [Paragraph(title, styles["Title"]), Spacer(1, 14)]
    if frame.empty:
        elements.append(Paragraph("No data available for this report.", styles["BodyText"]))
    else:
        visible = frame.head(40).fillna("").copy()
        values = [visible.columns.tolist()] + visible.astype(str).values.tolist()
        table = Table(values, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#15324B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CFD8E3")),
                    ("FONTSIZE", (0, 0), (-1, -1), 7),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
                ]
            )
        )
        elements.append(table)
        if len(frame) > 40:
            elements.extend([Spacer(1, 8), Paragraph("Showing first 40 rows.", styles["Italic"])])
    document.build(elements)
    return output.getvalue()
