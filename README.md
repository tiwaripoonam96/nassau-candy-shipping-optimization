# Nassau Candy Distributor: Factory Reallocation & Shipping Optimization

An analytics and decision-support system that tests factory-to-product assignments before anything changes on the factory floor. It quantifies shipping distance, lead time, logistics cost, and gross margin for any reassignment scenario, then recommends the configuration that performs best across the catalog.
## Project Links & Media
* **Live Interactive Dashboard:** (https://candyshippingproject.streamlit.app/)
* **Technical Research Paper:** (https://docs.google.com/document/d/1-0Zwh3Hy6OB8NKnLRXsWpi1SywqEuCsh4t5I2MiPLwU/edit?usp=drivesdk)
* **Project Walkthrough Video:** (https://drive.google.com/file/d/1k9qONbN22yVaQPT5UvRzPxK0vva_wwPJ/view?usp=sharing)
* **Internship Experience & Feedback:** (https://drive.google.com/file/d/1-KvcgKHGXBY1A7Dx4iGXmJSZC5PQznL1/view?usp=sharing)
*

## The problem

Nassau Candy assigns products to factories using static rules and legacy processes. That creates:

- Suboptimal shipping distances from factory to customer
- High lead times in certain regions
- Margin erosion from logistics inefficiency

Before this project there was no way to simulate a factory-product reassignment, measure its operational impact in advance, or recommend configurations across the full catalog.

## What's new

| Component | What it does |
|---|---|
| **Factory Reallocation Simulator** (Tab 2) | Pick a product, its current factory, and a proposed factory. See distance saved, lead time reduction, margin uplift in dollars, and a capacity risk check, all before-versus-after. |
| **Optimization Engine** (`factory_optimization.py`) | Evaluates every product against all five factories and ranks the best reassignments by projected savings. Writes `outputs/recommended_reassignments.csv`. |
| **AI Recommendations at Scale** (Tab 3) | Shows the top automated recommendations across the catalog with a one-click CSV download. |
| **Executive Overview** (Tab 1) | KPIs, regional bottleneck charts, factory utilization, and a factory network map. |
| **Lead-Time Predictor** (Tab 4) | Random Forest model that predicts delivery lead time for any order and compares all five factories for the same order. |

## Factory network

Each factory is placed at its real location, and distances are computed to the centre of every US customer state.

| Factory | Location |
|---|---|
| Lot's O' Nuts | Wichita, KS |
| Wicked Choccy's | Columbus, OH |
| Sugar Shack | Salt Lake City, UT |
| Secret Factory | Charlotte, NC |
| The Other Factory | Reno, NV |

The legacy static rules map each product division to one factory: Chocolate to Wicked Choccy's, Sugar to Sugar Shack, and Other to Lot's O' Nuts. The optimizer is free to move any product to any factory.

## Methodology

**Distance.** Haversine great-circle distance from factory to customer state, multiplied by a road-circuity factor (default 1.20) to approximate road miles.

**Lead time.** Each order's observed shipping days are adjusted by the change in distance, scaled by a slope estimated from your history. A move closer to customers shortens lead time; a move farther away lengthens it. Projected lead time can never fall below one day.

**Logistics cost.** Units shipped multiplied by road miles and a freight rate per unit-mile.

**Margin.** Gross margin after freight is (gross profit minus freight) divided by sales. Margin uplift is the change in this figure.

**Capacity risk.** Each factory's capacity is set from its current load (or a fair share of total volume, whichever is larger) times a headroom factor. A move is flagged LOW below 85% projected utilization, MEDIUM from 85% to 100%, and HIGH above 100%.

**Eligibility.** A move is recommended only if it saves at least the minimum savings threshold, does not add HIGH capacity risk, and does not lengthen lead time beyond the tolerance. The engine recommends the best eligible factory for each product, ranked by projected savings.

**Lead-time model.** A Random Forest regressor (300 trees) using ship mode, customer region and state, product division, fulfilling factory, distance, and units. It is saved to `shipping_duration_model.pkl` and retrained automatically if the file is missing or unreadable.

## Data

The app looks for a CSV whose filename contains "nassau", either in `data/` or in the project root. You can also point to a file explicitly:

```bash
export NASSAU_DATA_PATH=/path/to/your/file.csv   # macOS/Linux
set NASSAU_DATA_PATH=C:\path\to\your\file.csv    # Windows
```

Column names are matched flexibly. Headers such as `Ship Mode`, `State/Province`, `Gross Profit`, and `Order Date` are normalised automatically, and currency strings like `$20.50` are cleaned. If shipping days are missing, they are computed from order and ship dates.

If no dataset is found, or the file cannot be used, the app builds a synthetic sample dataset of 2,500 orders so it always runs. A warning is shown in the app whenever this happens.

## Quick start

```bash
# 1. Clone and enter the project
git clone https://github.com/tiwaripoonam96/nassau-candy-shipping-optimization.git
cd nassau-candy-shipping-optimization

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate the reallocation recommendations
python factory_optimization.py

# 5. Launch the dashboard
streamlit run app.py
```

Step 4 writes `outputs/recommended_reassignments.csv` and trains the lead-time model. Step 5 opens the app at http://localhost:8501.

## Project structure

```
.
├── app.py                        # Streamlit dashboard (four tabs)
├── factory_optimization.py       # Optimization engine, distance layer, ML model
├── requirements.txt              # Python dependencies
├── README.md
├── data/                         # Optional: place the Nassau Candy CSV here
├── outputs/
│   └── recommended_reassignments.csv
├── shipping_duration_model.pkl   # Created on first run
└── Nassau_Candy_ML_Project.ipynb # Original exploratory notebook
```

## Recommendation output

`outputs/recommended_reassignments.csv` contains one row per product that should move, ranked by projected savings:

| Column | Meaning |
|---|---|
| `priority_rank` | Rank by projected savings (1 is the highest) |
| `product_id`, `product_name`, `division` | Product identity |
| `current_factory`, `recommended_factory` | Proposed change |
| `projected_savings_usd` | Freight cost avoided over the dataset period |
| `distance_saved_mi` | Reduction in average per-order road distance |
| `lead_time_current_days`, `lead_time_proposed_days`, `lead_time_reduction_days` | Lead-time impact |
| `margin_before_pct`, `margin_after_pct`, `margin_uplift_pts` | Gross margin after freight, before and after the move |
| `capacity_utilization_pct`, `capacity_risk` | Capacity check at the recommended factory |
| `units`, `sales_usd` | Volume and revenue for the product |

## Customising the assumptions

All business assumptions live at the top of `factory_optimization.py`:

```python
ROAD_CIRCUITY_FACTOR = 1.20          # straight-line to road miles
FREIGHT_COST_PER_UNIT_MILE = 0.0002  # replace with your actual freight rate
LEAD_TIME_TOLERANCE_DAYS = 0.25      # allowed lead-time regression
MIN_SAVINGS_USD = 1.00               # ignore trivial moves
CAPACITY_HEADROOM = 1.25             # capacity relative to current or fair-share load
```

For accurate capacity checks, replace the derived capacities with your plants' real figures in `build_context()`.

## Limitations

- Factory capacity is modelled, not measured. Replace the derived values with actual plant capacity before acting on a risk flag.
- Freight cost uses a linear per-unit-mile rate. Carrier rate cards with weight breaks, minimums, or zone pricing would refine the estimate.
- Distances go to the geographic centre of each state, so intra-state variation is ignored.
- Savings are measured over the dataset period, not annualised.
- The lead-time slope assumes distance is the main driver of the change in lead time when a factory changes. Carrier and warehouse effects are not modelled separately.

## Requirements

Python 3.9 or later. See `requirements.txt` for the full list: Streamlit, pandas, NumPy, scikit-learn, joblib, and Plotly.
