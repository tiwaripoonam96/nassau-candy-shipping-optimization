"""
app.py - Nassau Candy Distributor | Factory Reallocation & Shipping Optimization

Launch with:
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from factory_optimization import (
    CAPACITY_HEADROOM,
    FACTORIES,
    FACTORY_NAMES,
    FREIGHT_COST_PER_UNIT_MILE,
    LEAD_TIME_TOLERANCE_DAYS,
    MODEL_PATH,
    ROAD_CIRCUITY_FACTOR,
    build_context,
    build_scenarios,
    compute_kpis,
    distance_factory_to_state,
    evaluate_move,
    factory_summary,
    load_dataset,
    load_or_train_model,
    predict_lead_time,
    product_catalog,
    recommend_reassignments,
    regional_summary,
)

st.set_page_config(
    page_title="Nassau Candy | Factory Reallocation Optimizer",
    page_icon="🍬",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached data and model loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Crunching shipping data...")
def load_all() -> dict:
    df, source, notes = load_dataset()
    ctx = build_context(df)
    scenarios = build_scenarios(df, ctx)
    return {
        "df": df,
        "source": source,
        "notes": notes,
        "ctx": ctx,
        "scenarios": scenarios,
        "recs": recommend_reassignments(scenarios),
        "kpis": compute_kpis(df),
        "regions": regional_summary(df),
        "factories": factory_summary(df, ctx),
        "catalog": product_catalog(df),
    }


@st.cache_resource(show_spinner="Loading lead-time model...")
def get_model():
    return load_or_train_model(load_all()["df"])


def fmt(value, pattern: str = "{:,.2f}", suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return pattern.format(value) + suffix


# ---------------------------------------------------------------------------
# Load data and sidebar
# ---------------------------------------------------------------------------
data = load_all()
df = data["df"]

with st.sidebar:
    st.header("About this run")
    st.write(f"**Data source:** {data['source']}")
    st.write(f"**Order lines:** {len(df):,}")
    st.markdown("**Assumptions (editable in factory_optimization.py)**")
    st.markdown(
        f"- Freight: ${FREIGHT_COST_PER_UNIT_MILE:.4f} per unit per road mile\n"
        f"- Road circuity factor: {ROAD_CIRCUITY_FACTOR}\n"
        f"- Capacity headroom: {CAPACITY_HEADROOM}x\n"
        f"- Max lead-time regression: {LEAD_TIME_TOLERANCE_DAYS} days"
    )
    st.caption("Freight cost is treated as a deduction from gross profit to get net margin.")

st.title("🍬 Nassau Candy: Factory Reallocation & Shipping Optimization")
st.caption(
    "Simulate factory-to-product reassignments, quantify their operational impact "
    "before execution, and recommend optimal configurations at scale."
)
for note in data["notes"]:
    st.warning(note)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Executive Overview",
    "2. Reassignment Simulator",
    "3. AI Recommendations",
    "4. Lead-Time Predictor",
])

# ---------------------------------------------------------------------------
# Tab 1 - Executive supply chain overview
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Executive Supply Chain Overview")
    k = data["kpis"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Orders", fmt(k["total_orders"], "{:,}"))
    c2.metric("Avg Lead Time", fmt(k["avg_lead_time_days"], "{:.2f}", " days"))
    c3.metric("Avg Shipping Distance", fmt(k["avg_shipping_distance_mi"], "{:,.0f}", " mi"))
    c4.metric("Gross Margin %", fmt(k["gross_margin_pct"], "{:.1f}", "%"))

    c5, c6 = st.columns(2)
    c5.metric("Logistics Cost (est.)", fmt(k["logistics_cost_usd"], "${:,.0f}"))
    c6.metric("Net Margin % after freight", fmt(k["net_margin_pct"], "{:.1f}", "%"))

    regions = data["regions"]
    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.bar(
            regions, x="region", y="avg_lead_time_days",
            color="avg_lead_time_days", color_continuous_scale="Reds",
            title="Regional bottlenecks: average lead time (days)",
            text_auto=".2f",
        )
        fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="Days")
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        fig = px.bar(
            regions, x="region", y="avg_distance_mi",
            color="avg_distance_mi", color_continuous_scale="Blues",
            title="Regional shipping distance from assigned factory (mi)",
            text_auto=",.0f",
        )
        fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="Miles")
        st.plotly_chart(fig, use_container_width=True)

    factories = data["factories"]
    col_c, col_d = st.columns(2)
    with col_c:
        fig = px.bar(
            factories, x="factory", y="utilization_pct",
            color="utilization_pct", color_continuous_scale="Oranges",
            title="Factory capacity utilization (%)",
            text_auto=".0f",
        )
        fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="% of capacity")
        st.plotly_chart(fig, use_container_width=True)
    with col_d:
        fig = px.scatter_geo(
            factories, lat="lat", lon="lon", hover_name="factory",
            hover_data={"location": True, "products": True, "lat": False, "lon": False},
            size="units", size_max=28, scope="usa",
            title="Factory network",
        )
        fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Regional summary**")
    st.dataframe(regions, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2 - Factory-product reassignment simulator (what-if engine)
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Factory-Product Reassignment Simulator")
    st.caption("Pick a product, its current factory, and a proposed factory. Impact recalculates instantly.")

    catalog = data["catalog"]
    labels = {r.product_id: f"{r.product_name} ({r.division})" for r in catalog.itertuples()}

    s1, s2, s3 = st.columns([2, 1, 1])
    product_id = s1.selectbox(
        "Product / Division",
        catalog["product_id"].tolist(),
        format_func=lambda pid: labels[pid],
        key="sim_product",
    )
    default_current = catalog.loc[catalog["product_id"] == product_id, "current_factory"].iloc[0]
    current = s2.selectbox(
        "Current factory",
        FACTORY_NAMES,
        index=FACTORY_NAMES.index(default_current),
        key=f"cur_{product_id}",
    )

    rec_match = data["recs"][data["recs"]["product_id"] == product_id]
    if not rec_match.empty and rec_match["recommended_factory"].iloc[0] != current:
        default_proposed = rec_match["recommended_factory"].iloc[0]
    else:
        default_proposed = next(f for f in FACTORY_NAMES if f != current)
    proposed = s3.selectbox(
        "Proposed new factory",
        FACTORY_NAMES,
        index=FACTORY_NAMES.index(default_proposed),
        key=f"prop_{product_id}_{current}",
    )

    product_rows = df[df["product_id"] == product_id]
    before = evaluate_move(product_rows, current, current, data["ctx"])
    after = evaluate_move(product_rows, current, proposed, data["ctx"])

    if proposed == current:
        st.info("Current and proposed factories are the same. Choose a different factory to see the impact of a move.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Distance Saved", fmt(after["distance_saved_mi"], "{:,.0f}", " mi"),
              help="Change in average per-order road distance to customers.")
    m2.metric("Lead Time Reduction", fmt(after["lead_time_reduction_days"], "{:.2f}", " days"))
    m3.metric("Margin Uplift ($)", fmt(after["projected_savings_usd"], "${:,.2f}"),
              delta=f"{after['margin_uplift_pts']:+.2f} pts margin")
    m4.metric("Capacity Utilization", fmt(after["capacity_utilization_pct"], "{:.0f}", "%"),
              delta=f"Risk: {after['capacity_risk']}", delta_color="off")

    if proposed != current:
        if after["lead_time_reduction_days"] < -LEAD_TIME_TOLERANCE_DAYS:
            st.warning("This move lengthens average lead time beyond the allowed tolerance. "
                       "The recommendation engine would reject it.")
        risk = after["capacity_risk"]
        if risk == "HIGH":
            st.error("Capacity risk is HIGH: the proposed factory would exceed its modelled capacity.")
        elif risk == "MEDIUM":
            st.warning("Capacity risk is MEDIUM: the proposed factory would run above 85% utilization.")
        else:
            st.success("Capacity risk is LOW: the proposed factory has headroom for this volume.")

    comparison = pd.DataFrame({
        "Metric": [
            "Avg shipping distance (mi)",
            "Avg lead time (days)",
            "Logistics cost (USD)",
            "Gross margin after freight (%)",
            "Capacity utilization (%)",
        ],
        "Current": [
            before["avg_distance_current_mi"],
            before["lead_time_current_days"],
            before["freight_cost_current_usd"],
            before["margin_before_pct"],
            before["capacity_utilization_pct"],
        ],
        "Proposed": [
            after["avg_distance_proposed_mi"],
            after["lead_time_proposed_days"],
            after["freight_cost_proposed_usd"],
            after["margin_after_pct"],
            after["capacity_utilization_pct"],
        ],
    })
    comparison["Change"] = comparison["Proposed"] - comparison["Current"]
    st.dataframe(comparison.round(2), use_container_width=True, hide_index=True)

    st.caption(
        f"Based on {int(after['units']):,} units across {len(product_rows):,} order lines. "
        f"Factory locations: {FACTORIES[current]['location']} (current) to "
        f"{FACTORIES[proposed]['location']} (proposed)."
    )

# ---------------------------------------------------------------------------
# Tab 3 - AI recommendation engine at scale
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("AI Recommendation Engine at Scale")
    st.caption(
        "Every product is evaluated against all five factories. A move is recommended only if it saves "
        "freight, keeps lead time within tolerance, and stays out of HIGH capacity risk."
    )
    recs = data["recs"]

    if recs.empty:
        st.info("No reassignment clears the savings, lead-time, and capacity guardrails. "
                "The current configuration is the best available under these assumptions.")
    else:
        r1, r2, r3 = st.columns(3)
        r1.metric("Products to reallocate", f"{len(recs):,}")
        r2.metric("Projected savings", f"${recs['projected_savings_usd'].sum():,.2f}")
        r3.metric("Avg lead-time reduction", f"{recs['lead_time_reduction_days'].mean():.2f} days")

        if len(recs) > 1:
            top_n = st.slider("Show top N recommendations", 1, len(recs), min(10, len(recs)))
        else:
            top_n = 1
        top = recs.head(top_n)

        st.dataframe(top, use_container_width=True, hide_index=True)

        fig = px.bar(
            top, x="product_name", y="projected_savings_usd",
            color="recommended_factory",
            title="Projected savings by product (USD, dataset period)",
            text_auto=".2f",
        )
        fig.update_layout(xaxis_title="", yaxis_title="USD")
        st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        label="Download recommended_reassignments.csv",
        data=recs.to_csv(index=False).encode("utf-8"),
        file_name="recommended_reassignments.csv",
        mime="text/csv",
        type="primary",
        disabled=recs.empty,
    )

# ---------------------------------------------------------------------------
# Tab 4 - ML lead-time predictor
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("ML Lead-Time Predictor")
    st.caption("Random Forest model trained on historical order lines to estimate shipping duration.")

    try:
        model, metrics, status = get_model()
    except Exception as exc:  # show a friendly message instead of crashing
        st.error(f"Could not train or load the lead-time model: {exc}")
        model = None

    if model is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Holdout MAE", fmt(metrics["mae_days"], "{:.2f}", " days"))
        m2.metric("Holdout R²", fmt(metrics["r2"], "{:.3f}"))
        m3.metric("Training rows", fmt(metrics["rows"], "{:,}"))
        st.caption(f"Model {status} ({MODEL_PATH.name}). Auto-trains if the file is missing or unreadable.")

        ship_modes = sorted(df["ship_mode"].unique().tolist())
        regions = sorted(df["region"].unique().tolist())
        states = sorted(df["state"].unique().tolist())
        divisions = sorted(df["division"].unique().tolist())

        c1, c2, c3 = st.columns(3)
        ship_mode = c1.selectbox(
            "Ship mode", ship_modes,
            index=ship_modes.index("Standard Class") if "Standard Class" in ship_modes else 0,
        )
        region = c2.selectbox("Customer region", regions)
        state = c3.selectbox("Customer state", states)

        c4, c5, c6 = st.columns(3)
        division = c4.selectbox("Product division", divisions)
        factory = c5.selectbox("Fulfilling factory", FACTORY_NAMES)
        units = c6.number_input("Units per order", min_value=1, max_value=10000, value=5, step=1)

        predicted = predict_lead_time(model, ship_mode, region, state, division, factory, units)
        distance = distance_factory_to_state(factory, state)

        p1, p2 = st.columns(2)
        p1.metric("Predicted lead time", f"{predicted:.1f} days")
        p2.metric("Road distance to customer", f"{distance:,.0f} mi",
                  help=f"From {FACTORIES[factory]['location']} to the centre of {state}.")

        st.markdown("**Same order fulfilled from each factory**")
        comparison = pd.DataFrame([
            {
                "factory": f,
                "location": FACTORIES[f]["location"],
                "road_miles": distance_factory_to_state(f, state),
                "predicted_lead_time_days": predict_lead_time(
                    model, ship_mode, region, state, division, f, units
                ),
            }
            for f in FACTORY_NAMES
        ]).round(2).sort_values("predicted_lead_time_days")

        fig = px.bar(
            comparison, x="factory", y="predicted_lead_time_days",
            color="predicted_lead_time_days", color_continuous_scale="Teal_r",
            hover_data={"location": True, "road_miles": True},
            title=f"Predicted lead time to {state} by fulfilling factory",
            text_auto=".1f",
        )
        fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="Days")
        st.plotly_chart(fig, use_container_width=True)
