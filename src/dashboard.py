"""Shared rendering functions for the Streamlit multipage application."""

import sqlite3
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics.advanced_metrics import (
    classify_abc_xyz,
    seasonal_demand_profiles,
    working_capital_metrics,
)
from src.analytics.assistant import answer_inventory_question
from src.analytics.inventory_metrics import build_alerts, inventory_kpis, sales_analytics
from src.analytics.reports import excel_report, pdf_report
from src.database.db_manager import DatabaseManager
from src.demo_data import ensure_sample_files
from src.forecasting.predict import (
    VALID_HORIZONS,
    forecast_all_products,
    load_model,
    recursive_predict,
)
from src.forecasting.explainability import (
    ShapUnavailableError,
    feature_importance,
    product_forecast_context,
    shap_summary_figure,
)
from src.forecasting.feature_engineering import make_supervised_frame
from src.forecasting.statistical_models import available_statistical_models
from src.forecasting.train import MovingAverageBaseline, train_forecasting_models
from src.optimization.decision_engine import build_inventory_recommendations
from src.optimization.engine import optimize_inventory
from src.optimization.scenarios import ScenarioAssumptions, simulate_inventory_scenario
from src.preprocessing.data_cleaner import clean_sales_data, daily_demand_series
from src.utils.validators import read_uploaded_file, validate_inventory_data, validate_sales_data

PAGE_TITLES = [
    "Executive Dashboard",
    "Product Management",
    "Inventory Overview",
    "Demand Forecasting",
    "ML Model Performance",
    "Inventory Optimization",
    "Stock Alerts",
    "ABC Analysis",
    "Sales Analytics",
    "Reports & Exports",
    "Data Upload",
    "Settings",
    "Advanced Analytics",
    "What-if Simulation",
    "AI Inventory Assistant",
]


@st.cache_resource
def get_database() -> DatabaseManager:
    return DatabaseManager()


def _data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    db = get_database()
    sales = db.get_sales()
    inventory = db.get_inventory()
    optimized = optimize_inventory(inventory, sales) if not inventory.empty else inventory
    return sales, inventory, optimized


def _page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def _currency(value: float) -> str:
    return f"${value:,.2f}"


def _show_empty(message: str = "No data yet. Upload your sales and inventory files to begin.") -> None:
    st.info(message)


def _filters(inventory: pd.DataFrame) -> pd.DataFrame:
    if inventory.empty:
        return inventory
    categories = sorted(inventory["Category"].dropna().astype(str).unique())
    selected = st.multiselect("Category", categories, default=categories, key="category_filter")
    search = st.text_input("Search product ID or name", key="product_search").strip().lower()
    filtered = inventory[inventory["Category"].astype(str).isin(selected)]
    if search:
        mask = filtered["Product_ID"].astype(str).str.lower().str.contains(search)
        mask |= filtered["Product_Name"].astype(str).str.lower().str.contains(search)
        filtered = filtered[mask]
    return filtered


def _load_demo_data() -> None:
    db = get_database()
    sales_path, inventory_path = ensure_sample_files()
    sales = validate_sales_data(pd.read_csv(sales_path))
    inventory = validate_inventory_data(pd.read_csv(inventory_path))
    db.save_sales(sales, origin="synthetic")
    db.save_inventory(inventory)
    st.success("Synthetic demo records were imported. They are labeled and stored separately from your uploads.")


def _render_executive() -> None:
    _page_header("Executive Dashboard", "A concise view of inventory health, demand, and replenishment exposure.")
    sales, inventory, optimized = _data()
    if inventory.empty:
        _show_empty()
        return
    if not sales.empty and "Data_Origin" in sales and sales["Data_Origin"].eq("synthetic").any():
        st.warning("Synthetic demo data is present. Forecasts and metrics are illustrative, not business-performance claims.")
    kpis = inventory_kpis(optimized)
    cols = st.columns(5)
    labels = [
        ("Products", str(kpis["products"])),
        ("Inventory value", _currency(kpis["inventory_value"])),
        ("Reorder actions", str(kpis["reorder_count"])),
        ("Out of stock", str(kpis["out_of_stock_count"])),
        ("Avg. turnover", f'{kpis["average_turnover"]:.2f}x'),
    ]
    for col, (label, value) in zip(cols, labels):
        col.metric(label, value)
    filtered = _filters(optimized)
    left, right = st.columns(2)
    with left:
        fig = px.bar(
            filtered.sort_values("Annual_Value", ascending=False).head(12),
            x="Product_ID",
            y="Annual_Value",
            color="ABC_Category",
            title="Annual consumption value",
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.pie(filtered, names="Status", title="Inventory status")
        st.plotly_chart(fig, use_container_width=True)
    alerts = build_alerts(optimized)
    st.subheader("Priority alerts")
    st.dataframe(alerts.head(10), use_container_width=True, hide_index=True)


def _render_products() -> None:
    _page_header("Product Management", "Create, update, inspect, and remove product and inventory records.")
    db = get_database()
    products = db.get_products()
    existing_ids = products["Product_ID"].astype(str).tolist() if not products.empty else []
    selected_id = st.selectbox("Product to edit", ["Create new product", *existing_ids])
    selected_product = (
        products.loc[products["Product_ID"].astype(str).eq(selected_id)].iloc[0]
        if selected_id != "Create new product"
        else None
    )

    def product_value(column: str, default: Any) -> Any:
        if selected_product is None or pd.isna(selected_product[column]):
            return default
        return selected_product[column]

    with st.expander("Add or update a product", expanded=products.empty):
        with st.form("product_form"):
            col1, col2 = st.columns(2)
            product_id = col1.text_input(
                "Product ID *",
                value="" if selected_product is None else selected_id,
            )
            product_name = col2.text_input(
                "Product name *", value=str(product_value("Product_Name", ""))
            )
            category = col1.text_input(
                "Category", value=str(product_value("Category", "Uncategorized"))
            )
            supplier_id = col2.text_input(
                "Supplier ID", value=str(product_value("Supplier_ID", ""))
            )
            stock = col1.number_input(
                "Current stock", min_value=0.0, value=float(product_value("Current_Stock", 0.0))
            )
            unit_cost = col2.number_input(
                "Unit cost", min_value=0.0, value=float(product_value("Unit_Cost", 0.0))
            )
            lead_time = col1.number_input(
                "Lead time (days)", min_value=0.0, value=float(product_value("Lead_Time_Days", 1.0))
            )
            lead_time_std = col2.number_input(
                "Lead-time std. dev. (days)",
                min_value=0.0,
                value=float(product_value("Lead_Time_Std_Days", 0.0)),
            )
            expiry_value = product_value("Expiry_Date", None)
            expiry = st.date_input(
                "Expiry date (optional)",
                value=pd.Timestamp(expiry_value).date() if expiry_value is not None else None,
            )
            on_order = col1.number_input(
                "On-order quantity",
                min_value=0.0,
                value=float(product_value("On_Order_Quantity", 0.0)),
            )
            receipt_value = product_value("Next_Receipt_Date", None)
            next_receipt = col2.date_input(
                "Next receipt date (optional)",
                value=pd.Timestamp(receipt_value).date() if receipt_value is not None else None,
            )
            submitted = st.form_submit_button("Save product", type="primary")
        if submitted:
            if not product_id.strip() or not product_name.strip():
                st.error("Product ID and product name are required.")
            else:
                try:
                    db.save_product(
                        {
                            "Product_ID": product_id,
                            "Product_Name": product_name,
                            "Category": category or "Uncategorized",
                            "Supplier_ID": supplier_id,
                            "Current_Stock": stock,
                            "Unit_Cost": unit_cost,
                            "Lead_Time_Days": lead_time,
                            "Lead_Time_Std_Days": lead_time_std,
                            "Expiry_Date": expiry.isoformat() if expiry else None,
                            "On_Order_Quantity": on_order,
                            "Next_Receipt_Date": next_receipt.isoformat() if next_receipt else None,
                        }
                    )
                    st.success("Product saved.")
                    st.rerun()
                except (ValueError, KeyError) as exc:
                    st.error(str(exc))
    products = db.get_products()
    if products.empty:
        _show_empty("No product records have been created yet.")
        return
    st.dataframe(_filters(products), use_container_width=True, hide_index=True)
    choices = products["Product_ID"].astype(str).tolist()
    selected = st.selectbox("Delete product", choices)
    if st.button("Delete selected product"):
        db.delete_product(selected)
        st.success(f"Deleted {selected} and its linked inventory and sales.")
        st.rerun()


def _render_inventory() -> None:
    _page_header("Inventory Overview", "Searchable inventory levels, valuation, reorder points, and stock coverage.")
    _, inventory, optimized = _data()
    if inventory.empty:
        _show_empty()
        return
    filtered = _filters(optimized)
    columns = [
        "Product_ID", "Product_Name", "Category", "Current_Stock", "On_Order_Quantity",
        "Inventory_Position", "Reorder_Point", "Safety_Stock",
        "Days_of_Inventory_On_Hand", "Inventory_Turnover", "Status",
    ]
    st.dataframe(filtered[columns], use_container_width=True, hide_index=True)
    st.plotly_chart(
        px.scatter(
            filtered,
            x="Daily_Demand_Mean",
            y="Current_Stock",
            size="Annual_Value",
            color="Status",
            hover_name="Product_ID",
            title="Stock versus daily demand",
        ),
        use_container_width=True,
    )


def _run_forecast(
    sales: pd.DataFrame, horizon: int, optional_models: tuple[str, ...] = ()
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    cleaned = clean_sales_data(sales)
    artifacts, performance = train_forecasting_models(
        cleaned, evaluation_horizon=horizon, optional_models=optional_models
    )
    forecast = forecast_all_products(cleaned, artifacts, horizon)
    st.session_state["forecast_artifacts"] = artifacts
    st.session_state["forecast_performance"] = performance
    st.session_state["forecast_results"] = forecast
    st.session_state["forecast_sales"] = cleaned
    return artifacts, performance, forecast


def _performance_from_artifacts(artifacts: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for product_id, artifact in artifacts.items():
        if artifact.get("candidate_metrics"):
            rows.extend(artifact["candidate_metrics"])
            continue
        rows.append(
            {
                "Product_ID": product_id,
                "Model": artifact["model_name"],
                **artifact.get("metrics", {}),
                "CV_MAE": artifact.get("cv_mae", float("nan")),
                "CV_Folds": 0,
                "Training_Rows": artifact.get("training_rows", 0),
                "Test_Rows": 0,
                "Selected": True,
            }
        )
    return pd.DataFrame(rows)


def _load_saved_forecasts(
    sales: pd.DataFrame, horizon: int
) -> tuple[dict[str, dict], pd.DataFrame, pd.DataFrame, list[str]]:
    cleaned = clean_sales_data(sales)
    artifacts = {}
    messages = []
    for product_id in sorted(cleaned["Product_ID"].astype(str).unique()):
        try:
            artifacts[product_id] = load_model(product_id)
        except FileNotFoundError:
            continue
        except (ValueError, OSError) as exc:
            messages.append(str(exc))
    performance = _performance_from_artifacts(artifacts)
    forecast = forecast_all_products(cleaned, artifacts, horizon)
    return artifacts, performance, forecast, messages


def _render_forecasting() -> None:
    _page_header("Demand Forecasting", "Train product-level forecasts using chronological holdouts and time-series cross-validation.")
    sales, _, _ = _data()
    if sales.empty:
        _show_empty("Upload about 73 days or more of sales history per product for the default model training threshold.")
        return
    horizon = st.select_slider("Forecast horizon (days)", options=[7, 15, 30, 60], value=30)
    optional_status = available_statistical_models()
    available_optional = [
        name for name, installed in optional_status.items() if installed
    ]
    unavailable_optional = [
        name for name, installed in optional_status.items() if not installed
    ]
    selected_optional = st.multiselect(
        "Additional native time-series models",
        options=available_optional,
        help="SARIMA and Prophet are opt-in because they are slower and require optional packages.",
    )
    if unavailable_optional:
        st.caption(
            "Optional methods not installed: "
            + ", ".join(unavailable_optional)
            + ". Install requirements-advanced.txt to enable them."
        )
    st.caption(
        "XGBoost and LightGBM are added automatically when installed. All candidates use chronological evaluation."
    )
    train_col, load_col = st.columns(2)
    train_clicked = train_col.button("Train and evaluate models", type="primary")
    load_clicked = load_col.button("Load saved models")
    if train_clicked:
        with st.spinner("Training candidate models product by product..."):
            try:
                _, performance, forecast = _run_forecast(
                    sales, horizon, tuple(selected_optional)
                )
                st.success(
                    f"Trained models for {performance['Product_ID'].nunique() if not performance.empty else 0} eligible product(s)."
                )
            except (ValueError, RuntimeError, OSError, ImportError) as exc:
                st.error(f"Forecasting failed: {exc}")
    if load_clicked:
        with st.spinner("Loading saved product models..."):
            try:
                artifacts, performance, forecast, messages = _load_saved_forecasts(
                    sales, horizon
                )
                if artifacts:
                    cleaned = clean_sales_data(sales)
                    st.session_state["forecast_artifacts"] = artifacts
                    st.session_state["forecast_performance"] = performance
                    st.session_state["forecast_results"] = forecast
                    st.session_state["forecast_sales"] = cleaned
                    st.success(f"Loaded saved models for {len(artifacts)} product(s).")
                else:
                    st.warning("No compatible saved models were found. Train models to create new artifacts.")
                for message in messages:
                    st.warning(message)
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Could not load saved models: {exc}")
    artifacts = st.session_state.get("forecast_artifacts", {})
    if not artifacts:
        st.info("Train models to see forecasts. Products with insufficient history are skipped.")
        return
    forecasts = forecast_all_products(
        st.session_state["forecast_sales"], artifacts, horizon
    )
    st.session_state["forecast_results"] = forecasts
    selected = st.selectbox("Product", sorted(artifacts))
    product_forecast = forecasts[forecasts["Product_ID"].eq(selected)]
    historical = st.session_state["forecast_sales"].query("Product_ID == @selected")
    artifact = artifacts[selected]
    fig = px.line(
        historical,
        x="Date",
        y="Quantity_Sold",
        title=f"Actual demand and {horizon}-day forecast · {selected}",
        labels={"Date": "Date", "Quantity_Sold": "Daily units"},
    )
    fig.update_traces(name="Actual demand", showlegend=True)
    if product_forecast["Forecast_Lower_90"].notna().all():
        fig.add_scatter(
            x=product_forecast["Date"],
            y=product_forecast["Forecast_Lower_90"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
            name="Lower interval",
        )
        fig.add_scatter(
            x=product_forecast["Date"],
            y=product_forecast["Forecast_Upper_90"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(46, 125, 50, 0.15)",
            name="Empirical 90% residual interval",
        )
    fig.add_scatter(
        x=product_forecast["Date"],
        y=product_forecast["Forecast_Demand"],
        mode="lines",
        name=f"Selected · {artifact['model_name']}",
    )
    baseline = recursive_predict(
        MovingAverageBaseline(),
        daily_demand_series(st.session_state["forecast_sales"], selected),
        horizon,
    )
    fig.add_scatter(
        x=baseline.index,
        y=baseline.to_numpy(),
        mode="lines",
        name="Recursive 7-day moving-average baseline",
        line={"dash": "dash"},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"Selected model: {artifact['model_name']} · trained {artifact.get('trained_at', 'date unavailable')} · "
        f"training period {artifact.get('training_start', 'unknown')} to {artifact.get('training_end', 'unknown')} · "
        f"recursive holdout MAE {artifact.get('metrics', {}).get('MAE', float('nan')):.3f} · "
        f"{artifact.get('interval_method') or 'prediction interval unavailable'}"
    )
    with st.expander("Explain this product forecast"):
        if artifact.get("model_type") == "native_time_series":
            st.info(
                "This native statistical model does not use the engineered regressor features. "
                "Review its seasonal demand profile under Advanced Analytics."
            )
        else:
            importance = feature_importance(artifact["model"])
            st.caption(
                "Global model importance describes which inputs the fitted model uses; it is not causal attribution."
            )
            st.plotly_chart(
                px.bar(
                    importance.head(10).sort_values("Importance"),
                    x="Importance",
                    y="Business_Factor",
                    orientation="h",
                    title="Most influential model inputs",
                ),
                use_container_width=True,
            )
            _, context = product_forecast_context(
                st.session_state["forecast_sales"], selected
            )
            st.write(
                f"For {context['Forecast_Date']} ({context['Weekday']}), recent inputs are: "
                f"{context['Most_Recent_Demand']:.1f} units yesterday, "
                f"{context['Mean_Demand_7_Days']:.2f}/day over 7 days, and "
                f"{context['Mean_Demand_30_Days']:.2f}/day over 30 days. "
                f"Historical mean for this weekday: {context['Historical_Mean_For_Weekday']:.2f}/day."
            )
            if st.button("Generate SHAP summary", key=f"shap_summary_{selected}"):
                history = daily_demand_series(
                    st.session_state["forecast_sales"], selected
                )
                background = make_supervised_frame(history).dropna()
                try:
                    figure = shap_summary_figure(artifact["model"], background)
                    st.pyplot(figure)
                except ShapUnavailableError as exc:
                    st.info(str(exc))
                except (ValueError, RuntimeError, ImportError) as exc:
                    st.error(f"SHAP explanation failed: {exc}")
    st.dataframe(product_forecast, use_container_width=True, hide_index=True)
    st.download_button(
        "Download forecasts (CSV)",
        forecasts.to_csv(index=False).encode("utf-8"),
        "demand_forecasts.csv",
        "text/csv",
    )
    if "Data_Origin" in sales and sales["Data_Origin"].eq("synthetic").any():
        st.warning("Synthetic observations are included. Forecast accuracy on them is not real-world performance.")


def _render_performance() -> None:
    _page_header("ML Model Performance", "Chronological holdout metrics and per-product candidate comparison.")
    performance = st.session_state.get("forecast_performance", pd.DataFrame())
    if performance.empty:
        _show_empty("Run model training from Demand Forecasting to populate evaluation metrics.")
        return
    product = st.selectbox("Product", sorted(performance["Product_ID"].unique()), key="metric_product")
    view = performance[performance["Product_ID"].eq(product)].sort_values("CV_MAE")
    st.caption("Model selection metric: mean chronological cross-validation MAE; chronological holdout MAE is the fallback.")
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(view, x="Model", y="MAE", title="Holdout MAE by model"), use_container_width=True)
    artifact = st.session_state["forecast_artifacts"][product]
    st.metric("Selected model", artifact["model_name"])
    trained_at = artifact.get("trained_at")
    metadata = st.columns(3)
    metadata[0].metric(
        "Training date",
        pd.to_datetime(trained_at).strftime("%Y-%m-%d %H:%M UTC")
        if trained_at
        else "Legacy model",
    )
    metadata[1].metric(
        "Training period",
        f"{artifact.get('training_start', 'unknown')} – {artifact.get('training_end', 'unknown')}",
    )
    metadata[2].metric(
        "Evaluation",
        f"Recursive {artifact.get('evaluation_horizon_days', 'legacy')}d",
    )


def _render_optimization() -> None:
    _page_header("Inventory Optimization", "Recommended safety stock, reorder points, EOQ, and stockout risk.")
    sales, inventory, _ = _data()
    if inventory.empty:
        _show_empty()
        return
    service_level = st.slider("Target service level", 0.80, 0.99, 0.95, 0.01)
    order_cost = st.number_input("Cost per purchase order", min_value=0.0, value=50.0)
    holding_rate = st.slider("Annual holding-cost rate", 0.05, 0.60, 0.25, 0.01)
    optimized = optimize_inventory(
        inventory, sales, service_level=service_level, order_cost=order_cost,
        holding_cost_rate=holding_rate,
    )
    view = _filters(optimized)
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("Download recommendations (CSV)", view.to_csv(index=False), "inventory_recommendations.csv")
    st.caption(
        "Assumptions: demand and lead-time variation are independent; demand statistics use the latest 90 calendar days. "
        "Reorder quantities use on-hand plus on-order stock; undated inbound is not counted in forecast stockout alerts. "
        "Statistical stockout risk is based on on-hand stock. Order cost defaults to $50 and annual holding cost to 25% of unit cost."
    )
    capital = working_capital_metrics(optimized, holding_cost_rate=holding_rate)
    capital_cols = st.columns(3)
    capital_cols[0].metric("On-hand working capital", _currency(capital["on_hand_value"]))
    capital_cols[1].metric(
        "Inventory-position value", _currency(capital["inventory_position_value"])
    )
    capital_cols[2].metric(
        "Estimated annual carrying cost",
        _currency(capital["annual_carrying_cost"]),
    )
    st.caption(
        f"Estimated excess-position value: {_currency(capital['excess_position_value'])}; "
        f"annual carrying-cost exposure: {_currency(capital['excess_annual_carrying_cost'])}. "
        "These are policy estimates, not guaranteed savings."
    )
    st.subheader("Explainable reorder recommendations")
    recommendations = build_inventory_recommendations(
        optimized, sales, holding_cost_rate=holding_rate
    )
    st.dataframe(
        recommendations,
        use_container_width=True,
        hide_index=True,
    )
    supplier_data = optimized.loc[
        optimized["Supplier_ID"].fillna("").astype(str).str.strip().ne("")
    ]
    st.subheader("Supplier lead-time analysis")
    if supplier_data.empty:
        st.info("Supplier-level lead-time analysis is unavailable because no Supplier_ID values are recorded.")
    else:
        supplier_summary = (
            supplier_data.groupby("Supplier_ID", as_index=False)
            .agg(
                Products=("Product_ID", "nunique"),
                Average_Lead_Time_Days=("Lead_Time_Days", "mean"),
                Lead_Time_Std_Days=("Lead_Time_Std_Days", "mean"),
                Units_On_Order=("On_Order_Quantity", "sum"),
            )
        )
        st.dataframe(supplier_summary, use_container_width=True, hide_index=True)


def _render_alerts() -> None:
    _page_header("Stock Alerts", "Prioritized stock, replenishment, excess, dead-stock, expiry, and forecast alerts.")
    sales, inventory, optimized = _data()
    if inventory.empty:
        _show_empty()
        return
    forecast = st.session_state.get("forecast_results")
    alerts = build_alerts(optimized, forecast)
    if (
        optimized["On_Order_Quantity"].gt(0)
        & optimized["Next_Receipt_Date"].isna()
    ).any():
        st.info(
            "Some on-order quantities have no expected receipt date. They affect reorder position, "
            "but predicted stockout alerts will not count them as available within lead time."
        )
    if alerts.empty:
        st.success("No current inventory alerts.")
        return
    severity = st.multiselect("Severity", ["Critical", "High", "Medium", "Low"], default=["Critical", "High", "Medium", "Low"])
    st.dataframe(alerts[alerts["Severity"].isin(severity)], use_container_width=True, hide_index=True)
    if sales.empty:
        st.caption("Predicted-stockout alerts become available after training and generating a forecast.")


def _render_abc() -> None:
    _page_header("ABC Analysis", "Prioritize products by annual consumption value (annualized demand × unit cost).")
    sales, inventory, optimized = _data()
    if inventory.empty:
        _show_empty()
        return
    st.plotly_chart(
        px.bar(optimized, x="Product_ID", y="Annual_Value", color="ABC_Category", title="Annual consumption value by product"),
        use_container_width=True,
    )
    st.dataframe(optimized[["Product_ID", "Category", "Annual_Demand", "Annual_Value", "Cumulative_Value_Share", "ABC_Category"]], use_container_width=True, hide_index=True)
    st.caption("A/B/C cutoffs are 70%/90% cumulative value. The product crossing a cutoff is assigned to the class whose band contains its value.")
    segmented = classify_abc_xyz(optimized, sales)
    st.subheader("ABC-XYZ portfolio")
    if sales.empty:
        st.info("XYZ variability classes require observed daily sales history.")
    else:
        st.plotly_chart(
            px.density_heatmap(
                segmented,
                x="ABC_Category",
                y="XYZ_Category",
                title="Products by annual value and demand variability",
                text_auto=True,
            ),
            use_container_width=True,
        )
        st.dataframe(
            segmented[
                [
                    "Product_ID",
                    "ABC_Category",
                    "Demand_CV",
                    "XYZ_Category",
                    "ABC_XYZ",
                    "Demand_Window_Days",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )


def _render_advanced_analytics() -> None:
    _page_header(
        "Advanced Analytics",
        "Demand variability, seasonality, inventory exposure, and ABC-XYZ segmentation.",
    )
    sales, inventory, optimized = _data()
    if inventory.empty:
        _show_empty()
        return
    if sales.empty:
        _show_empty("Upload sales history to calculate demand variability and seasonality.")
        return
    working = working_capital_metrics(optimized)
    cols = st.columns(3)
    cols[0].metric("Current on-hand value", _currency(working["on_hand_value"]))
    cols[1].metric("Inventory-position value", _currency(working["inventory_position_value"]))
    cols[2].metric("Estimated excess carrying exposure", _currency(working["excess_annual_carrying_cost"]))
    segmented = classify_abc_xyz(optimized, sales)
    st.subheader("ABC-XYZ classification")
    st.dataframe(
        segmented[
            [
                "Product_ID",
                "Category",
                "ABC_Category",
                "Demand_CV",
                "XYZ_Category",
                "ABC_XYZ",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    product = st.selectbox("Product seasonal profile", sorted(sales["Product_ID"].astype(str).unique()))
    weekday, monthly = seasonal_demand_profiles(sales, product)
    left, right = st.columns(2)
    left.plotly_chart(
        px.bar(weekday, x="Weekday", y="Mean_Daily_Demand", title="Mean demand by weekday"),
        use_container_width=True,
    )
    right.plotly_chart(
        px.bar(monthly, x="Month_Number", y="Mean_Daily_Demand", title="Mean demand by month"),
        use_container_width=True,
    )
    st.caption(
        "XYZ classes use coefficient of variation on the most recent 90 calendar days: "
        "X ≤ 0.5, Y ≤ 1.0, Z > 1.0. Missing days between a product's first and last observed date are treated as zero demand."
    )


def _render_scenario() -> None:
    _page_header(
        "What-if Simulation",
        "Compare deterministic policy outcomes without changing persisted inventory or sales.",
    )
    sales, inventory, _ = _data()
    if inventory.empty or sales.empty:
        _show_empty("Both inventory records and sales history are required for scenario analysis.")
        return
    with st.form("scenario_form"):
        col1, col2, col3 = st.columns(3)
        growth = col1.slider("Demand growth (%)", -50, 100, 0, 5)
        lead_delta = col2.slider("Lead-time change (days)", -14, 30, 0, 1)
        cost_change = col3.slider("Unit-cost change (%)", -50, 100, 0, 5)
        holding_rate = col1.slider("Annual holding-cost rate", 0.0, 0.60, 0.25, 0.01)
        order_cost = col2.number_input("Order cost", min_value=0.0, value=50.0)
        service_level = col3.slider("Target service level", 0.80, 0.99, 0.95, 0.01)
        use_budget = st.checkbox("Apply a purchase budget")
        budget = (
            st.number_input("Purchase budget", min_value=0.0, value=1000.0)
            if use_budget
            else None
        )
        submitted = st.form_submit_button("Run scenario", type="primary")
    if submitted:
        assumptions = ScenarioAssumptions(
            demand_growth_pct=float(growth),
            lead_time_change_days=float(lead_delta),
            unit_cost_change_pct=float(cost_change),
            holding_cost_rate=holding_rate,
            order_cost=order_cost,
            purchase_budget=budget,
            service_level=service_level,
        )
        try:
            summary, details = simulate_inventory_scenario(
                inventory, sales, assumptions
            )
            st.session_state["scenario_summary"] = summary
            st.session_state["scenario_details"] = details
        except ValueError as exc:
            st.error(f"Could not run scenario: {exc}")
    summary = st.session_state.get("scenario_summary", pd.DataFrame())
    details = st.session_state.get("scenario_details", pd.DataFrame())
    if summary.empty:
        st.info("Set scenario assumptions and run a simulation to compare against current policy.")
        return
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.dataframe(details, use_container_width=True, hide_index=True)
    st.download_button(
        "Download scenario detail (CSV)",
        details.to_csv(index=False).encode("utf-8"),
        "inventory_scenario.csv",
        "text/csv",
    )
    st.caption(
        "Budget allocation is a transparent greedy priority rule (stockout risk, then annual value), "
        "not a globally optimal supplier/transport plan. Service level is 1 minus mean estimated stockout risk across products with demand."
    )


def _render_assistant() -> None:
    _page_header(
        "AI Inventory Assistant",
        "Query-only answers from saved records and generated forecasts; no purchase actions are available.",
    )
    sales, inventory, optimized = _data()
    if inventory.empty:
        _show_empty()
        return
    forecast = st.session_state.get("forecast_results")
    st.caption(
        "Try: “How much stock is available for P001?”, “What is the reorder quantity for P003?”, "
        "“What is total inventory value?”, or “Show supplier performance.”"
    )
    if "assistant_history" not in st.session_state:
        st.session_state["assistant_history"] = []
    for role, message in st.session_state["assistant_history"]:
        with st.chat_message(role):
            st.write(message)
    question = st.chat_input("Ask about stock, forecasts, reorder actions, risk, or sales")
    if question:
        answer = answer_inventory_question(
            question, optimized, sales, forecast
        )
        st.session_state["assistant_history"].extend(
            [("user", question), ("assistant", answer)]
        )
        st.rerun()


def _render_sales() -> None:
    _page_header("Sales Analytics", "Revenue and product demand trends based on uploaded or explicitly imported demo history.")
    sales, _, optimized = _data()
    if sales.empty:
        _show_empty("Upload sales history to view sales analytics.")
        return
    start, end = st.columns(2)
    min_date = pd.to_datetime(sales["Date"]).min().date()
    max_date = pd.to_datetime(sales["Date"]).max().date()
    start_date = start.date_input("From", value=min_date, min_value=min_date, max_value=max_date)
    end_date = end.date_input("To", value=max_date, min_value=min_date, max_value=max_date)
    if start_date > end_date:
        st.error("The start date must be on or before the end date.")
        return
    view = sales.loc[pd.to_datetime(sales["Date"]).dt.date.between(start_date, end_date)].copy()
    monthly, category, products = sales_analytics(view)
    if "Inventory_Matched" in view.columns:
        unmatched = view.loc[~view["Inventory_Matched"].astype(bool)]
        if not unmatched.empty:
            unmatched_products = (
                unmatched.groupby("Product_ID", as_index=False)
                .agg(Sales_Rows=("Date", "size"), Units_Sold=("Quantity_Sold", "sum"))
            )
            st.warning(
                f"{len(unmatched_products)} product(s) in this sales range do not have matching inventory records; they are grouped as Unmatched Product."
            )
            st.dataframe(unmatched_products, use_container_width=True, hide_index=True)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.line(monthly, x="Month", y="Revenue", title="Monthly revenue")
            .update_layout(xaxis_title="Month", yaxis_title="Revenue")
            .update_yaxes(tickprefix="$", separatethousands=True),
            use_container_width=True,
        )
    with right:
        st.plotly_chart(
            px.bar(category, x="Category", y="Revenue", title="Revenue by category")
            .update_layout(xaxis_title="Category", yaxis_title="Revenue")
            .update_yaxes(tickprefix="$", separatethousands=True),
            use_container_width=True,
        )
    st.subheader("Best-selling products")
    st.dataframe(products.head(20), use_container_width=True, hide_index=True)
    if not optimized.empty:
        st.subheader("Slow-moving products")
        st.dataframe(
            optimized.sort_values("Inventory_Turnover")[["Product_ID", "Inventory_Turnover", "Days_of_Inventory_On_Hand", "Current_Stock"]].head(20),
            use_container_width=True,
            hide_index=True,
        )


def _render_reports() -> None:
    _page_header("Reports & Exports", "Export inventory, sales, optimization, and alert snapshots.")
    sales, inventory, optimized = _data()
    if inventory.empty and sales.empty:
        _show_empty()
        return
    alerts = build_alerts(optimized) if not optimized.empty else pd.DataFrame()
    sheets = {
        "Inventory": inventory,
        "Optimization": optimized,
        "Sales": sales,
        "Alerts": alerts,
    }
    valid_sheets = {name: frame for name, frame in sheets.items() if not frame.empty}
    try:
        xlsx = excel_report(valid_sheets)
        st.download_button("Download Excel report", xlsx, "inventory_intelligence_report.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        pdf = pdf_report("Smart Inventory Intelligence Report", optimized if not optimized.empty else sales)
        st.download_button("Download PDF summary", pdf, "inventory_intelligence_report.pdf", "application/pdf")
    except (ValueError, OSError, ImportError) as exc:
        st.error(f"Could not generate report: {exc}")
    st.caption("PDF reports include up to 40 rows in a readable summary table; Excel includes full available datasets.")


def _render_upload() -> None:
    _page_header("Data Upload", "Validate and persist sales and inventory records from CSV or Excel.")
    st.info("Required sales columns: Date, Product_ID, Quantity_Sold, Unit_Price. Inventory: Product_ID, Product_Name, Category, Current_Stock, Unit_Cost, Lead_Time_Days.")
    st.caption(
        "Optional inventory columns: Lead_Time_Std_Days, Supplier_ID, Expiry_Date, "
        "On_Order_Quantity, Next_Receipt_Date. Omitting optional columns preserves saved values."
    )
    sample_sales, sample_inventory = ensure_sample_files()
    col1, col2 = st.columns(2)
    col1.download_button("Download synthetic sales sample (20 products, 365 days)", sample_sales.read_bytes(), sample_sales.name, "text/csv")
    col2.download_button("Download synthetic inventory sample", sample_inventory.read_bytes(), sample_inventory.name, "text/csv")
    st.caption("Sample data is synthetic, clearly labeled, and is not imported unless you explicitly choose to load it in Settings.")
    sales_file = st.file_uploader("Sales file", type=["csv", "xlsx"], key="sales_upload")
    inventory_file = st.file_uploader("Inventory file", type=["csv", "xlsx"], key="inventory_upload")
    if st.button("Validate and save uploaded files", type="primary"):
        try:
            db = get_database()
            saved = []
            if sales_file:
                sales_frame = clean_sales_data(
                    validate_sales_data(read_uploaded_file(sales_file, sales_file.name))
                )
                db.save_sales(sales_frame, origin="real")
                saved.append(f"{len(sales_frame)} sales rows")
            if inventory_file:
                inventory_frame = validate_inventory_data(read_uploaded_file(inventory_file, inventory_file.name))
                db.save_inventory(inventory_frame)
                saved.append(f"{len(inventory_frame)} inventory records")
            if not saved:
                st.warning("Choose at least one file before saving.")
            else:
                st.success("Saved " + " and ".join(saved) + ". Existing unrelated products and records were preserved.")
                st.rerun()
        except (ValueError, OSError, ImportError) as exc:
            st.error(str(exc))
    sales, inventory, _ = _data()
    st.write(f"Persisted sales rows: {len(sales):,} · Inventory records: {len(inventory):,}")


def _render_settings() -> None:
    _page_header("Settings", "Adjust forecasting assumptions, inspect data coverage, or import clearly labeled synthetic demo data.")
    sales, inventory, _ = _data()
    col1, col2, col3 = st.columns(3)
    col1.metric("Sales rows", f"{len(sales):,}")
    col2.metric("Inventory items", f"{len(inventory):,}")
    if not sales.empty:
        col3.metric("Sales data source", "Synthetic demo" if sales["Data_Origin"].eq("synthetic").all() else "Includes uploaded data")
        st.caption(f"History window: {pd.to_datetime(sales['Date']).min().date()} to {pd.to_datetime(sales['Date']).max().date()}")
    st.subheader("Forecasting assumptions")
    st.write("The app uses 7/15/30/60-day recursive forecasts, chronological 80/20 holdout, and 3-fold expanding-window TimeSeriesSplit when enough rows are available. Model selection minimizes recursive CV MAE at the selected forecast horizon.")
    st.write("Inventory defaults: 95% service level, $50 order cost, 25% annual holding-cost rate; these can be adjusted on Inventory Optimization.")
    st.subheader("Synthetic demo data")
    st.warning("Importing creates synthetic records with DEMO-* product IDs. Do not interpret generated metrics or accuracy as real business results.")
    consent = st.checkbox("I understand this imports illustrative synthetic data.")
    if st.button("Import synthetic demo data", disabled=not consent):
        try:
            _load_demo_data()
            st.rerun()
        except (ValueError, OSError, ImportError) as exc:
            st.error(f"Could not import demo data: {exc}")


_RENDERERS = {
    "Executive Dashboard": _render_executive,
    "Product Management": _render_products,
    "Inventory Overview": _render_inventory,
    "Demand Forecasting": _render_forecasting,
    "ML Model Performance": _render_performance,
    "Inventory Optimization": _render_optimization,
    "Stock Alerts": _render_alerts,
    "ABC Analysis": _render_abc,
    "Sales Analytics": _render_sales,
    "Reports & Exports": _render_reports,
    "Data Upload": _render_upload,
    "Settings": _render_settings,
    "Advanced Analytics": _render_advanced_analytics,
    "What-if Simulation": _render_scenario,
    "AI Inventory Assistant": _render_assistant,
}


def render_page(title: str) -> None:
    """Render a named page and surface unexpected page errors in Streamlit."""
    st.markdown(
        """
        <style>
        .stApp { background: #f5f7fa; }
        [data-testid="stMetric"] { background: white; border: 1px solid #e3e9f0;
          padding: 14px; border-radius: 10px; }
        section[data-testid="stSidebar"] { background: #102a43; }
        section[data-testid="stSidebar"] * { color: #f3f7fb; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    try:
        _RENDERERS[title]()
    except (sqlite3.Error, KeyError, ValueError, OSError) as exc:
        st.error(f"Unable to load this page: {exc}")
