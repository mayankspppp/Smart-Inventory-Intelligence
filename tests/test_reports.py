import pandas as pd

from src.analytics.reports import excel_report, pdf_report


def test_reports_generate_downloadable_workbooks_and_pdfs():
    frame = pd.DataFrame({"Product_ID": ["A"], "Stock": [5]})
    workbook = excel_report({"Inventory": frame})
    pdf = pdf_report("Inventory summary", frame)
    assert workbook.startswith(b"PK")
    assert pdf.startswith(b"%PDF")
