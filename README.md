# Smart Inventory Intelligence

An inventory analytics application for product-level demand forecasting, reorder planning, stock-risk monitoring, and operational reporting. It accepts CSV and Excel data, persists records in SQLite, and offers a Streamlit dashboard.

> **Data and model caution:** forecasts depend on the quality, length, and representativeness of uploaded history. Synthetic demo data is supplied only to exercise the application; it does not demonstrate real-world accuracy or business performance.

## Features

- Validated sales/inventory CSV and Excel uploads, duplicate-row handling, date and numeric checks, and demand-outlier flags.
- Product/day demand series with missing calendar days represented as zero.
- Moving-average, linear regression, random forest, and gradient-boosting forecast candidates.
- Chronological holdout and expanding-window time-series cross-validation; product-specific Joblib model artifacts.
- Forecast horizons of 7, 15, 30, and 60 days.
- Safety stock, reorder point, EOQ, ABC, inventory turnover, days on hand, stockout probability estimate, excess, dead-stock, and reorder quantity.
- Persistent SQLite product, sales, and inventory records, with product create/update/delete workflows.
- Twelve Streamlit views: executive dashboard, product management, inventory overview, demand forecasting, model performance, optimization, alerts, ABC, sales analytics, reports, upload, and settings.
- Plotly charts, searchable/category-filtered tables, CSV downloads, Excel workbooks, and PDF summaries.
- A reproducible synthetic sample of 20 products and 365 days of daily data. It is generated separately under `data/sample/` and is never imported into the database automatically.

## Technology

Python 3.11+, Streamlit, Pandas, NumPy, scikit-learn, Plotly, Matplotlib, Seaborn, Joblib, SQLite, OpenPyXL, SciPy, ReportLab, and pytest.

## Architecture

```text
app.py                         Streamlit entry point
pages/                         Eleven additional Streamlit pages
src/
  analytics/                   KPIs, alerts, sales metrics, PDF/Excel reports
  database/                    SQLite persistence and product CRUD
  forecasting/                 Features, training, evaluation, and prediction
  optimization/                Safety stock, ROP, EOQ, ABC, risk calculations
  preprocessing/               Validated/cleaned daily demand series
  utils/                       Upload readers and schema validators
  dashboard.py                 Shared page rendering and workflows
  demo_data.py                 Labeled synthetic data generation
tests/                         Unit tests for the core workflows
data/sample/                   Synthetic demonstration CSVs (created if absent)
data/inventory.db              Runtime SQLite database (created when the app runs)
models/saved_models/           Product-level Joblib model artifacts
```

## Installation and launch

Use Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The application creates its SQLite schema and sample files when needed. It does not seed or replace database records at startup. The generated `DEMO-*` records are imported only after an explicit confirmation in **Settings**.

If your shell reports `streamlit: command not found`, activate `.venv` and run `python -m streamlit run app.py` from the project directory. This uses Streamlit installed in the active Python environment.

Run tests with:

```bash
python -m pytest
```

## Data formats

### Sales file

Required columns:

| Column | Meaning |
|---|---|
| `Date` | Sale date |
| `Product_ID` | Product key |
| `Quantity_Sold` | Non-negative units sold; zero is valid |
| `Unit_Price` | Non-negative selling price |

`Category` is optional and defaults to `Uncategorized`. Column names are normalized case-insensitively. Repeated product/date sales are aggregated for modeling. Exact duplicate input records are removed; unusual quantity outliers are flagged but not silently clipped.

### Inventory file

Required columns: `Product_ID`, `Product_Name`, `Category`, `Current_Stock`, `Unit_Cost`, and `Lead_Time_Days`. Optional columns are `Lead_Time_Std_Days`, `Supplier_ID`, `Expiry_Date`, `On_Order_Quantity`, and `Next_Receipt_Date`. Duplicate product IDs, invalid numbers or dates, and negative stock/cost/lead-time/order quantities are rejected with an actionable message. Omitting optional fields during a later upload preserves their saved values.

Existing SQLite inventory tables are upgraded additively when the app starts. The migration adds on-order quantity (default `0`) and next receipt date (nullable) without replacing existing rows.

Both formats accept `.csv` and `.xlsx` files. Downloadable synthetic examples are available on **Data Upload**.

## Forecasting methodology

Sales are cleaned, grouped by product and date, and reindexed onto a daily calendar; missing product-days are zero-demand days. The feature set includes weekday, month, quarter, weekend, 1/7/14/28-day lags, 7/14/30-day rolling means, 7-day rolling standard deviation, a chronological trend index, and annual/weekly seasonal sin/cos terms. Rolling and lag features use only data strictly preceding the target date; training examples begin after 28 history days are available.

Candidates are a seven-day moving-average baseline, linear regression, random forest, and gradient boosting. Each eligible product gets an 80/20 chronological holdout. Candidates are compared with expanding-window `TimeSeriesSplit` folds using recursive predictions at the selected horizon (7, 15, 30, or 60 days); the lowest mean recursive CV MAE is selected, with chronological holdout MAE as fallback when CV cannot run. Holdout MAE, RMSE, MAPE, and WAPE are reported separately. MAPE excludes zero-actual observations and is undefined when all actuals are zero; WAPE is undefined when total absolute actual demand is zero. Products with fewer than 45 supervised examples (about 73 daily observations) are skipped. Recursive multi-step predictions are non-negative and update future lag/rolling features with prior predictions. A nearly flat forecast is retained when backtesting supports a stable conditional mean; forecast variation is not fabricated.

New model artifacts are versioned and contain the selected model, training/evaluation dates, horizon, holdout metrics, and candidate comparisons. Existing legacy `.joblib` files are not overwritten. An artifact with an incompatible feature schema is rejected and should be retrained.

The model-selection metric and current model artifacts are local application files. A forecast is not a guarantee of future demand; seasonal and promotion effects absent from the source data cannot be learned.

## Inventory formulas and assumptions

- **Demand during lead time:** `mean daily demand × mean lead time`.
- **Safety stock:** `Z × sqrt(L × σd² + d̄² × σL²)`, where `Z` is the standard Normal quantile for the selected service level, `L` is mean lead time, `σd` is daily demand standard deviation, `d̄` is mean daily demand, and `σL` is lead-time standard deviation. Demand and lead-time variation are assumed independent.
- **Reorder point:** `d̄ × L + safety stock`.
- **EOQ:** `sqrt(2 × annual demand × order cost / annual holding cost per unit)`. Dashboard defaults are order cost `$50` and annual holding cost `25% × unit cost`; configure them to suit your operation.
- **Annual consumption value for ABC:** recent 90-day average demand annualized to 365 days, multiplied by unit cost. A/B/C cutoffs are 70%/90% cumulative value; zero-value products are classified C.
- **Inventory position:** current on-hand stock plus recorded on-order quantity. **Recommended reorder quantity:** at inventory position at/below ROP, the larger of EOQ and the quantity needed to reach ROP; otherwise zero. This assumes all recorded on-order stock will eventually be received.
- **Inventory turnover:** estimated annual consumption value divided by current on-hand inventory value. **Days on hand:** current stock divided by mean daily demand; coverage for excess-inventory detection includes on-order stock.
- **Stockout risk:** Normal-tail probability that demand over mean supplier lead time exceeds current stock, using demand and lead-time variability. It is an approximation and is unavailable as a calibrated probability when no variability evidence exists.
- **Predicted stockout alert:** cumulative daily forecast demand is checked only through supplier lead time. On-order units count as available on/after `Next_Receipt_Date`; inbound quantity without a receipt date is not counted by this alert. A forecast shorter than the supplier lead time is insufficient to evaluate this alert.
- **Excess inventory:** more than 120 days of demand covered by on-hand plus on-order inventory. **Dead stock:** no recent demand, or no sale for 90 days when sales history is available.
- **Supplier lead-time analysis:** shown only for inventory records with a non-empty `Supplier_ID`; otherwise the dashboard explains that supplier-level analysis is unavailable.

The demand statistics currently use up to the latest 90 calendar days of available records; a very short history can therefore make recommendations unstable. Treat outputs as decision support and validate policy assumptions with procurement stakeholders.

## Screenshots

These are screenshots already present in the project. No executive-dashboard screenshot is available.

| Page | Screenshot |
|---|---|
| Product Management | ![Product Management](screenshots/product%20management.png) |
| Inventory Overview | ![Inventory Overview](screenshots/inventory%20overview.png) |
| Demand Forecasting | ![Demand Forecasting](screenshots/demand%20forecasting.png) |
| ML Model Performance | ![ML Model Performance](screenshots/ml%20model%20performance.png) |
| Inventory Optimization | ![Inventory Optimization](screenshots/inventory%20optimization.png) |
| Stock Alerts | ![Stock Alerts](screenshots/stock%20alerts.png) |
| ABC Analysis | ![ABC Analysis](screenshots/abc%20analysis.png) |
| Sales Analytics | ![Sales Analytics](screenshots/sales%20analytics.png) |
| Data Upload | ![Data Upload](screenshots/data%20upload.png) |

## Future improvements

- Per-location and lot-level inventory, purchase-order lifecycle, and supplier performance.
- Promotion, pricing, holiday, and stock-availability features for forecasting.
- Backtesting across rolling business periods and forecast prediction intervals.
- Role-based access control, audit history, and scheduled alert delivery.
- Calibrated stockout probabilities and organization-specific service-level policies.
