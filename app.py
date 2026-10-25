
import itertools

import pandas as pd
import streamlit as st
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Nassau Candy Analytics",
    page_icon="📦",
    layout="wide"
)

@st.cache_resource
def load_shipping_model():
    model_path = Path(__file__).parent / "shipping_duration_model.pkl"
    return joblib.load(model_path)

st.title("📦 Nassau Candy Shipping & Profitability")
st.write(
    "Explore shipping performance, sales, profitability, "
    "and a factory allocation optimization prototype."
)

# =========================================================
# PART 1: REAL DATASET ANALYTICS
# =========================================================

st.header("1. Business Analytics")

uploaded_file = st.file_uploader(
    "Upload the Nassau Candy CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        required = [
            "Order ID", "Sales", "Gross Profit",
            "Cost", "Ship Mode", "Order Date", "Ship Date"
        ]

        missing = [col for col in required if col not in df.columns]

        if missing:
            st.error(
                "Missing required columns: " + ", ".join(missing)
            )
        else:
            df["Order Date"] = pd.to_datetime(
                df["Order Date"], errors="coerce"
            )
            df["Ship Date"] = pd.to_datetime(
                df["Ship Date"], errors="coerce"
            )

            df["Shipping Days"] = (
                df["Ship Date"] - df["Order Date"]
            ).dt.days

            st.subheader("Business overview")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Unique Orders",
                f"{df['Order ID'].nunique():,}"
            )
            c2.metric(
                "Total Sales",
                f"{df['Sales'].sum():,.2f}"
            )
            c3.metric(
                "Gross Profit",
                f"{df['Gross Profit'].sum():,.2f}"
            )

            total_sales = df["Sales"].sum()
            margin = (
                df["Gross Profit"].sum() / total_sales * 100
                if total_sales != 0 else 0
            )

            c4.metric("Gross Profit Margin", f"{margin:.2f}%")

            st.subheader("Shipping performance")

            shipping = (
                df.dropna(subset=["Shipping Days"])
                .query("`Shipping Days` >= 0")
                .groupby("Ship Mode")["Shipping Days"]
                .mean()
                .sort_values()
            )

            if not shipping.empty:
                st.bar_chart(shipping)
            else:
                st.info("No valid shipping-duration data found.")

            st.subheader("Profitability by region")

            if "Region" in df.columns:
                regional_profit = (
                    df.groupby("Region")["Gross Profit"]
                    .sum()
                    .sort_values(ascending=False)
                )
                st.bar_chart(regional_profit)

            st.subheader("Dataset preview")
            st.dataframe(df.head(20), use_container_width=True)

            st.caption(
                "Shipping Days measures order-to-ship time, "
                "not necessarily delivery time. The uploaded dataset "
                "does not provide actual factory assignments or "
                "factory-level shipping costs."
            )

    except Exception as e:
        st.error(f"Unable to read this CSV: {e}")

else:
    st.info("Upload your CSV file to view business analytics.")


# =========================================================
# PART 2: FACTORY ALLOCATION OPTIMIZATION PROTOTYPE
# =========================================================

st.divider()
st.header("2. Factory Reallocation Simulator")

st.warning(
    "Educational prototype: all factories, capacities, orders, "
    "eligibility rules, and shipping costs below are hypothetical. "
    "Results do not represent actual Nassau Candy operations."
)

st.write(
    "The simulator assigns each order to an eligible factory, "
    "respects factory capacity, and searches for the lowest total "
    "shipping cost using the example data."
)

factories = pd.DataFrame({
    "Factory": ["Factory A", "Factory B", "Factory C"],
    "Capacity": [100, 120, 80]
})

orders = pd.DataFrame({
    "Order ID": ["Order 1", "Order 2", "Order 3", "Order 4"],
    "Product": ["Chocolate", "Gummies", "Chocolate", "Gummies"],
    "Destination": ["North", "South", "East", "West"],
    "Units": [30, 40, 25, 35]
})

# Hypothetical cost per unit shipped to each destination.
shipping_cost = pd.DataFrame(
    {
        "North": [4, 6, 5],
        "South": [7, 3, 6],
        "East": [5, 4, 2],
        "West": [6, 5, 4]
    },
    index=factories["Factory"]
)

# True means the factory is allowed to make that product.
eligibility = pd.DataFrame(
    {
        "Chocolate": [True, True, False],
        "Gummies": [True, False, True]
    },
    index=factories["Factory"]
)

with st.expander("View hypothetical input data"):
    st.write("Factory capacities")
    st.dataframe(factories, use_container_width=True)

    st.write("Orders")
    st.dataframe(orders, use_container_width=True)

    st.write("Shipping cost per unit")
    st.dataframe(shipping_cost, use_container_width=True)

    st.write("Product eligibility (True = allowed)")
    st.dataframe(eligibility, use_container_width=True)

if st.button("Optimize Factory Allocation", type="primary"):
    factory_names = factories["Factory"].tolist()
    capacities = {
        row["Factory"]: int(row["Capacity"])
        for _, row in factories.iterrows()
    }

    # Find eligible factories for every order.
    choices = []

    for _, order in orders.iterrows():
        eligible_factories = [
            factory
            for factory in factory_names
            if bool(
                eligibility.loc[factory, order["Product"]]
            )
        ]
        choices.append(eligible_factories)

    # Exhaustively test possible assignments for this small demo.
    best_assignment = None
    best_cost = float("inf")

    for assignment in itertools.product(*choices):
        used_capacity = {factory: 0 for factory in factory_names}
        total_cost = 0

        for i, factory in enumerate(assignment):
            order = orders.iloc[i]
            used_capacity[factory] += int(order["Units"])

            unit_cost = float(
                shipping_cost.loc[factory, order["Destination"]]
            )
            total_cost += int(order["Units"]) * unit_cost

        # Reject assignments that exceed any factory's capacity.
        if any(
            used_capacity[factory] > capacities[factory]
            for factory in factory_names
        ):
            continue

        if total_cost < best_cost:
            best_cost = total_cost
            best_assignment = assignment

    if best_assignment is None:
        st.error(
            "No feasible allocation exists for the current "
            "orders, capacities, and eligibility rules."
        )
    else:
        results = []

        for i, factory in enumerate(best_assignment):
            order = orders.iloc[i]
            unit_cost = float(
                shipping_cost.loc[factory, order["Destination"]]
            )

            results.append({
                "Order ID": order["Order ID"],
                "Product": order["Product"],
                "Destination": order["Destination"],
                "Units": int(order["Units"]),
                "Assigned Factory": factory,
                "Cost per Unit": unit_cost,
                "Total Shipping Cost": int(order["Units"]) * unit_cost
            })

        optimal_df = pd.DataFrame(results)

        # Validate the allocation before showing results.
        assert len(optimal_df) == len(orders)
        assert optimal_df["Order ID"].is_unique

        for _, row in optimal_df.iterrows():
            assert bool(
                eligibility.loc[
                    row["Assigned Factory"], row["Product"]
                ]
            )

        assigned_by_factory = (
            optimal_df.groupby("Assigned Factory")["Units"].sum()
        )

        for _, factory_row in factories.iterrows():
            factory = factory_row["Factory"]
            assigned = int(assigned_by_factory.get(factory, 0))
            assert assigned <= int(factory_row["Capacity"])

        st.success("Optimal allocation found; validation passed.")

        st.subheader("Recommended factory assignments")
        st.dataframe(optimal_df, use_container_width=True)

        st.subheader("Optimization summary")

        c1, c2, c3 = st.columns(3)
        c1.metric("Orders Assigned", f"{len(optimal_df)} / {len(orders)}")
        c2.metric("Total Shipping Cost", f"{best_cost:,.2f}")
        c3.metric("Factories Used", str(
            optimal_df["Assigned Factory"].nunique()
        ))

        st.subheader("Factory capacity utilization")

        capacity_results = factories.copy()
        capacity_results["Units Assigned"] = (
            capacity_results["Factory"]
            .map(assigned_by_factory)
            .fillna(0)
            .astype(int)
        )
        capacity_results["Remaining Capacity"] = (
            capacity_results["Capacity"]
            - capacity_results["Units Assigned"]
        )
        capacity_results["Utilization (%)"] = (
            capacity_results["Units Assigned"]
            / capacity_results["Capacity"] * 100
        ).round(2)

        st.dataframe(capacity_results, use_container_width=True)

        st.bar_chart(
            capacity_results.set_index("Factory")["Utilization (%)"]
        )

        csv_data = optimal_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download allocation results (CSV)",
            data=csv_data,
            file_name="factory_allocation_demo.csv",
            mime="text/csv"
        )

        st.caption(
            "The reported cost is calculated from hypothetical "
            "per-unit shipping costs. It is not a measured saving "
            "against actual factory operations."
        )

# =========================================================
# PART 3: ML SHIPPING DURATION PREDICTOR
# =========================================================

st.divider()
st.header("3. ML Shipping Duration Predictor")

st.write(
    "Predict estimated order-to-ship duration using the trained "
    "machine learning model."
)

model_features = [
    "Ship Mode",
    "Division",
    "Region",
    "Sales",
    "Units",
    "Gross Profit",
    "Cost"
]

if uploaded_file is None:
    st.info("Upload your Nassau Candy CSV above to use the predictor.")

elif not all(col in df.columns for col in model_features):
    st.warning(
        "Your CSV is missing required model features: "
        + ", ".join(
            col for col in model_features if col not in df.columns
        )
    )

else:
    try:
        model = load_shipping_model()

        with st.form("ml_prediction_form"):
            st.subheader("Enter order details")

            ship_mode = st.selectbox(
                "Ship Mode",
                sorted(df["Ship Mode"].dropna().unique())
            )

            division = st.selectbox(
                "Division",
                sorted(df["Division"].dropna().unique())
            )

            region = st.selectbox(
                "Region",
                sorted(df["Region"].dropna().unique())
            )

            sales = st.number_input(
                "Sales", min_value=0.0, value=100.0
            )

            units = st.number_input(
                "Units", min_value=0, value=10, step=1
            )

            gross_profit = st.number_input(
                "Gross Profit", value=50.0
            )

            cost = st.number_input(
                "Cost", min_value=0.0, value=50.0
            )

            predict = st.form_submit_button(
                "Predict Shipping Duration"
            )

        if predict:
            input_df = pd.DataFrame([{
                "Ship Mode": ship_mode,
                "Division": division,
                "Region": region,
                "Sales": sales,
                "Units": units,
                "Gross Profit": gross_profit,
                "Cost": cost
            }])

            prediction = float(model.predict(input_df)[0])

            if prediction < 0:
                st.warning(
                    f"The model returned {prediction:.2f} days. "
                    "Please review the model output."
                )
            else:
                st.metric(
                    "Estimated Order-to-Ship Duration",
                    f"{prediction:.1f} days"
                )

                st.caption(
                    "This is an estimate, not a guaranteed "
                    "delivery time."
                )

    except Exception as e:
        st.error(
            "Unable to load or run the ML model. "
            "Check the model file and package versions."
        )
        st.exception(e)
