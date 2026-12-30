"""
factory_optimization.py
=======================
Nassau Candy Distributor - Factory Reallocation & Shipping Optimization Engine.

Responsibilities
----------------
1. Load Nassau Candy order data from a local CSV, or build a synthetic sample
   dataset automatically if no CSV is found, so the app never crashes.
2. Map each factory to its real location and compute road-adjusted Haversine
   distances from every factory to every US customer state.
3. Compare the current static factory-to-product rules against every alternative
   factory for every product: shipping distance, lead time, freight cost,
   gross margin, and capacity risk.
4. Produce a ranked reallocation table in outputs/recommended_reassignments.csv.
5. Train (or load) a Random Forest model that predicts shipping duration.

Command line
------------
    python factory_optimization.py
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_CSV = OUTPUT_DIR / "recommended_reassignments.csv"
MODEL_PATH = BASE_DIR / "shipping_duration_model.pkl"

# ---------------------------------------------------------------------------
# Business assumptions - adjust these to match your operations
# ---------------------------------------------------------------------------
EARTH_RADIUS_MILES = 3958.8
ROAD_CIRCUITY_FACTOR = 1.20          # straight-line miles -> approximate road miles
FREIGHT_COST_PER_UNIT_MILE = 0.0002  # USD per unit shipped per road mile
LEAD_TIME_TOLERANCE_DAYS = 0.25      # max lead-time regression allowed for a move
MIN_SAVINGS_USD = 1.00               # ignore moves that save less than this
CAPACITY_HEADROOM = 1.25             # capacity = max(current load, fair share) x headroom
RISK_MEDIUM_UTILIZATION = 0.85
RISK_HIGH_UTILIZATION = 1.00
DEFAULT_DAYS_PER_MILE = 1 / 500      # fallback lead-time slope when data is too thin
MIN_ROWS_FOR_SLOPE = 30

# ---------------------------------------------------------------------------
# Factories (real locations) and legacy static rules
# ---------------------------------------------------------------------------
FACTORIES: Dict[str, Dict] = {
    "Lot's O' Nuts": {"location": "Wichita, KS", "lat": 37.6872, "lon": -97.3301},
    "Wicked Choccy's": {"location": "Columbus, OH", "lat": 39.9612, "lon": -82.9988},
    "Sugar Shack": {"location": "Salt Lake City, UT", "lat": 40.7608, "lon": -111.8910},
    "Secret Factory": {"location": "Charlotte, NC", "lat": 35.2271, "lon": -80.8431},
    "The Other Factory": {"location": "Reno, NV", "lat": 39.5296, "lon": -119.8138},
}
FACTORY_NAMES: List[str] = list(FACTORIES.keys())

# Legacy process: each product division is always produced at one factory.
STATIC_DIVISION_RULES: Dict[str, str] = {
    "Chocolate": "Wicked Choccy's",
    "Sugar": "Sugar Shack",
    "Other": "Lot's O' Nuts",
}
DEFAULT_STATIC_FACTORY = "The Other Factory"

# ---------------------------------------------------------------------------
# US state centroids: (full name, abbreviation, latitude, longitude)
# ---------------------------------------------------------------------------
STATE_TABLE: List[Tuple[str, str, float, float]] = [
    ("Alabama", "AL", 32.806, -86.791),
    ("Alaska", "AK", 61.370, -152.404),
    ("Arizona", "AZ", 33.729, -111.431),
    ("Arkansas", "AR", 34.969, -92.373),
    ("California", "CA", 36.116, -119.681),
    ("Colorado", "CO", 39.059, -105.311),
    ("Connecticut", "CT", 41.597, -72.755),
    ("Delaware", "DE", 39.318, -75.507),
    ("District of Columbia", "DC", 38.907, -77.037),
    ("Florida", "FL", 27.766, -81.687),
    ("Georgia", "GA", 33.040, -83.643),
    ("Hawaii", "HI", 21.094, -157.498),
    ("Idaho", "ID", 44.240, -114.478),
    ("Illinois", "IL", 40.349, -88.986),
    ("Indiana", "IN", 39.849, -86.258),
    ("Iowa", "IA", 42.011, -93.210),
    ("Kansas", "KS", 38.526, -96.726),
    ("Kentucky", "KY", 37.668, -84.670),
    ("Louisiana", "LA", 31.169, -91.868),
    ("Maine", "ME", 44.693, -69.381),
    ("Maryland", "MD", 39.063, -76.802),
    ("Massachusetts", "MA", 42.230, -71.530),
    ("Michigan", "MI", 43.326, -84.536),
    ("Minnesota", "MN", 45.694, -93.900),
    ("Mississippi", "MS", 32.741, -89.678),
    ("Missouri", "MO", 38.456, -92.288),
    ("Montana", "MT", 46.921, -110.454),
    ("Nebraska", "NE", 41.125, -98.268),
    ("Nevada", "NV", 38.313, -117.055),
    ("New Hampshire", "NH", 43.452, -71.563),
    ("New Jersey", "NJ", 40.298, -74.521),
    ("New Mexico", "NM", 34.840, -106.248),
    ("New York", "NY", 42.165, -74.948),
    ("North Carolina", "NC", 35.630, -79.806),
    ("North Dakota", "ND", 47.528, -99.784),
    ("Ohio", "OH", 40.388, -82.764),
    ("Oklahoma", "OK", 35.565, -96.928),
    ("Oregon", "OR", 44.572, -122.070),
    ("Pennsylvania", "PA", 40.590, -77.209),
    ("Rhode Island", "RI", 41.680, -71.511),
    ("South Carolina", "SC", 33.856, -80.945),
    ("South Dakota", "SD", 44.299, -99.438),
    ("Tennessee", "TN", 35.747, -86.692),
    ("Texas", "TX", 31.054, -97.563),
    ("Utah", "UT", 40.150, -111.862),
    ("Vermont", "VT", 44.045, -72.710),
    ("Virginia", "VA", 37.769, -78.170),
    ("Washington", "WA", 47.400, -121.490),
    ("West Virginia", "WV", 38.491, -80.954),
    ("Wisconsin", "WI", 44.268, -89.616),
    ("Wyoming", "WY", 42.756, -107.302),
]
STATE_BY_ABBR: Dict[str, Tuple[float, float]] = {
    abbr: (lat, lon) for _, abbr, lat, lon in STATE_TABLE
}
STATE_ABBR_BY_NAME: Dict[str, str] = {
    name.lower(): abbr for name, abbr, _, _ in STATE_TABLE
}

_REGION_GROUPS = {
    "West": ["WA", "OR", "CA", "NV", "ID", "MT", "WY", "UT", "CO", "AZ", "NM", "AK", "HI"],
    "Central": ["ND", "SD", "NE", "KS", "MN", "IA", "MO", "WI", "IL", "IN", "MI", "OH", "OK"],
    "South": ["TX", "AR", "LA", "MS", "AL", "GA", "FL", "SC", "NC", "TN", "KY", "VA", "WV", "MD", "DE", "DC"],
    "East": ["ME", "NH", "VT", "MA", "RI", "CT", "NY", "NJ", "PA"],
}
REGION_BY_STATE: Dict[str, str] = {
    abbr: region for region, abbrs in _REGION_GROUPS.items() for abbr in abbrs
}

# ---------------------------------------------------------------------------
# Column handling
# ---------------------------------------------------------------------------
COLUMN_ALIASES: Dict[str, List[str]] = {
    "order_id": ["order_id", "orderid", "order"],
    "order_date": ["order_date", "orderdate"],
    "ship_date": ["ship_date", "shipdate"],
    "ship_mode": ["ship_mode", "shipmode", "shipping_mode"],
    "shipping_days": ["shipping_days", "lead_time", "shipping_duration", "days_to_ship"],
    "region": ["region", "regional_zone"],
    "state": ["state", "state_province", "state_region", "province"],
    "product_id": ["product_id", "productid"],
    "product_name": ["product_name", "productname", "product"],
    "division": ["division", "product_division", "category"],
    "sales": ["sales", "revenue"],
    "units": ["units", "quantity", "qty"],
    "cost": ["cost", "cogs", "total_cost"],
    "gross_profit": ["gross_profit", "grossprofit", "profit"],
    "factory": ["factory", "current_factory", "assigned_factory", "plant"],
}
REQUIRED_COLUMNS = ["state", "sales", "product_id"]

MODEL_CATEGORICAL = ["ship_mode", "region", "state", "division", "factory"]
MODEL_NUMERIC = ["distance_mi", "units"]
MODEL_FEATURES = MODEL_CATEGORICAL + MODEL_NUMERIC

RECOMMENDATION_COLUMNS = [
    "priority_rank", "product_id", "product_name", "division",
    "current_factory", "recommended_factory", "projected_savings_usd",
    "distance_saved_mi", "avg_distance_current_mi", "avg_distance_proposed_mi",
    "lead_time_current_days", "lead_time_proposed_days", "lead_time_reduction_days",
    "margin_before_pct", "margin_after_pct", "margin_uplift_pts",
    "capacity_utilization_pct", "capacity_risk", "units", "sales_usd",
]

# Synthetic sample data settings
PRODUCT_CATALOG = [
    # product_id, product_name, division, unit price (USD), gross margin
    ("CH-100", "Wicked Choccy's Fudge Bar", "Chocolate", 3.25, 0.44),
    ("CH-101", "Dark Chocolate Bark", "Chocolate", 4.10, 0.46),
    ("CH-102", "Milk Chocolate Truffles", "Chocolate", 5.50, 0.41),
    ("CH-103", "Peanut Butter Cups", "Chocolate", 2.75, 0.38),
    ("SU-200", "Sugar Shack Gummy Bears", "Sugar", 2.10, 0.52),
    ("SU-201", "Sour Sugar Rods", "Sugar", 1.85, 0.49),
    ("SU-202", "Rock Candy Sticks", "Sugar", 2.40, 0.55),
    ("SU-203", "Lollipop Assortment", "Sugar", 3.00, 0.50),
    ("OT-300", "Lot's O' Nuts Roasted Almonds", "Other", 4.75, 0.36),
    ("OT-301", "Trail Mix Crunch", "Other", 3.60, 0.33),
    ("OT-302", "Fruit Chew Pack", "Other", 2.30, 0.47),
    ("OT-303", "Mint Tin Assortment", "Other", 3.85, 0.43),
]
SHIP_MODE_BASE_DAYS = {"Same Day": 1.0, "First Class": 2.0, "Second Class": 3.0, "Standard Class": 4.0}
SHIP_MODE_PROBS = [0.05, 0.20, 0.25, 0.50]
STATE_WEIGHTS = {
    "CA": 6, "TX": 5, "NY": 4, "FL": 4, "IL": 3, "PA": 3, "OH": 3, "GA": 3, "NC": 3,
    "MI": 2, "NJ": 2, "VA": 2, "WA": 2, "AZ": 2, "MA": 2, "TN": 2, "IN": 2, "MO": 2,
    "MD": 2, "WI": 2, "CO": 2, "MN": 2,
}


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def haversine_miles(lat1, lon1, lat2, lon2):
    """Great-circle distance in miles. Accepts scalars, arrays or Series."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def road_miles(lat1, lon1, lat2, lon2):
    """Approximate road miles = straight-line Haversine x circuity factor."""
    return haversine_miles(lat1, lon1, lat2, lon2) * ROAD_CIRCUITY_FACTOR


def distance_factory_to_state(factory: str, state_abbr: str) -> float:
    """Road miles from a factory to the centroid of a customer state."""
    lat, lon = STATE_BY_ABBR[state_abbr]
    f = FACTORIES[factory]
    return float(road_miles(f["lat"], f["lon"], lat, lon))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _safe_mean(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def _risk_label(utilization: float) -> str:
    if utilization > RISK_HIGH_UTILIZATION:
        return "HIGH"
    if utilization > RISK_MEDIUM_UTILIZATION:
        return "MEDIUM"
    return "LOW"


def _normalise_col(name) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case, snake-case column names and map common aliases to canonical names."""
    df = df.copy()
    df.columns = [_normalise_col(c) for c in df.columns]
    rename: Dict[str, str] = {}
    taken = set(df.columns)
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in taken:
            continue
        for alias in aliases:
            if alias in taken and alias not in rename:
                rename[alias] = canonical
                taken.add(canonical)
                break
    df = df.rename(columns=rename)
    return df.loc[:, ~df.columns.duplicated()]


def _to_number(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def _to_state_abbr(value) -> Optional[str]:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if len(text) == 2 and text.upper() in STATE_BY_ABBR:
        return text.upper()
    return STATE_ABBR_BY_NAME.get(text.lower())


def _match_factory(value) -> Optional[str]:
    if pd.isna(value):
        return None
    key = re.sub(r"[^a-z]", "", str(value).lower())
    for name in FACTORY_NAMES:
        if re.sub(r"[^a-z]", "", name.lower()) == key:
            return name
    return None


# ---------------------------------------------------------------------------
# Data loading, synthetic fallback, and preparation
# ---------------------------------------------------------------------------
def find_dataset_path() -> Optional[Path]:
    """Locate the Nassau Candy CSV. NASSAU_DATA_PATH env var takes priority."""
    env_path = os.environ.get("NASSAU_DATA_PATH")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    for folder in (DATA_DIR, BASE_DIR):
        if not folder.is_dir():
            continue
        matches = [p for p in sorted(folder.glob("*.csv")) if "nassau" in p.name.lower()]
        if matches:
            return matches[0]
    return None


def _read_csv_safely(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def generate_synthetic_data(n_orders: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Realistic-looking sample orders so the app always has data to show."""
    rng = np.random.default_rng(seed)
    state_abbrs = list(STATE_BY_ABBR.keys())
    weights = np.array([STATE_WEIGHTS.get(a, 1.0) for a in state_abbrs], dtype=float)
    weights = weights / weights.sum()
    mode_names = list(SHIP_MODE_BASE_DAYS.keys())
    start = pd.Timestamp("2024-01-01")

    product_idx = rng.integers(0, len(PRODUCT_CATALOG), size=n_orders)
    state_idx = rng.choice(len(state_abbrs), size=n_orders, p=weights)
    mode_idx = rng.choice(len(mode_names), size=n_orders, p=SHIP_MODE_PROBS)
    units = rng.integers(1, 13, size=n_orders)
    day_offsets = rng.integers(0, 730, size=n_orders)

    records = []
    for i in range(n_orders):
        pid, pname, division, price, margin = PRODUCT_CATALOG[int(product_idx[i])]
        abbr = state_abbrs[int(state_idx[i])]
        mode = mode_names[int(mode_idx[i])]
        factory = STATIC_DIVISION_RULES.get(division, DEFAULT_STATIC_FACTORY)
        dist = distance_factory_to_state(factory, abbr)
        days = SHIP_MODE_BASE_DAYS[mode] + dist / 700.0 + rng.normal(0, 0.6)
        days = int(np.clip(round(days), 1, 12))
        sales = round(float(units[i]) * price * rng.uniform(0.95, 1.05), 2)
        gross_profit = round(sales * margin * rng.uniform(0.9, 1.1), 2)
        order_date = start + pd.Timedelta(days=int(day_offsets[i]))
        records.append({
            "order_id": f"US-{i + 1:06d}",
            "order_date": order_date.date().isoformat(),
            "ship_date": (order_date + pd.Timedelta(days=days)).date().isoformat(),
            "ship_mode": mode,
            "region": REGION_BY_STATE[abbr],
            "state": abbr,
            "product_id": pid,
            "product_name": pname,
            "division": division,
            "factory": factory,
            "sales": sales,
            "units": int(units[i]),
            "cost": round(sales - gross_profit, 2),
            "gross_profit": gross_profit,
            "shipping_days": days,
        })
    return pd.DataFrame(records)


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw table and add geography, distance, and factory fields."""
    df = standardise_columns(raw)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required column(s): {', '.join(missing)}")

    df["state_abbr"] = df["state"].map(_to_state_abbr)
    df = df[df["state_abbr"].notna()].copy()
    if df.empty:
        raise ValueError("no rows contain recognisable US state names or codes")

    for col in ["sales", "units", "cost", "gross_profit", "shipping_days"]:
        if col in df.columns:
            df[col] = _to_number(df[col])

    df["sales"] = df["sales"].fillna(0.0)
    if "units" not in df.columns:
        df["units"] = 1.0
    df["units"] = df["units"].fillna(1.0)

    if "gross_profit" not in df.columns:
        cost = df["cost"] if "cost" in df.columns else df["sales"] * 0.6
        df["gross_profit"] = df["sales"] - cost
    df["gross_profit"] = df["gross_profit"].fillna(0.0)
    if "cost" not in df.columns:
        df["cost"] = df["sales"] - df["gross_profit"]

    if "shipping_days" not in df.columns:
        df["shipping_days"] = np.nan
    if df["shipping_days"].isna().all() and {"order_date", "ship_date"} <= set(df.columns):
        order_dt = pd.to_datetime(df["order_date"], errors="coerce")
        ship_dt = pd.to_datetime(df["ship_date"], errors="coerce")
        df["shipping_days"] = (ship_dt - order_dt).dt.days.astype(float)

    if "order_id" not in df.columns:
        df["order_id"] = [f"ORD-{i + 1:06d}" for i in range(len(df))]
    df["order_id"] = df["order_id"].astype(str)

    df["product_id"] = df["product_id"].fillna("UNKNOWN").astype(str).str.strip()
    if "product_name" not in df.columns:
        df["product_name"] = df["product_id"]
    df["product_name"] = df["product_name"].fillna(df["product_id"]).astype(str)

    if "division" not in df.columns:
        df["division"] = "Other"
    df["division"] = df["division"].fillna("Other").astype(str).str.strip().str.title()

    if "ship_mode" not in df.columns:
        df["ship_mode"] = "Standard Class"
    df["ship_mode"] = df["ship_mode"].fillna("Standard Class").astype(str).str.strip()

    derived_region = df["state_abbr"].map(REGION_BY_STATE).fillna("Other")
    if "region" in df.columns:
        df["region"] = df["region"].fillna(derived_region).astype(str).str.strip().str.title()
    else:
        df["region"] = derived_region

    static_factory = df["division"].map(STATIC_DIVISION_RULES).fillna(DEFAULT_STATIC_FACTORY)
    if "factory" in df.columns:
        df["factory"] = df["factory"].map(_match_factory).fillna(static_factory)
    else:
        df["factory"] = static_factory

    df = df.reset_index(drop=True)
    df["state"] = df["state_abbr"]
    df["cust_lat"] = df["state_abbr"].map(lambda a: STATE_BY_ABBR[a][0]).astype(float)
    df["cust_lon"] = df["state_abbr"].map(lambda a: STATE_BY_ABBR[a][1]).astype(float)
    df["factory_lat"] = df["factory"].map(lambda f: FACTORIES[f]["lat"]).astype(float)
    df["factory_lon"] = df["factory"].map(lambda f: FACTORIES[f]["lon"]).astype(float)
    df["distance_mi"] = road_miles(
        df["factory_lat"].to_numpy(), df["factory_lon"].to_numpy(),
        df["cust_lat"].to_numpy(), df["cust_lon"].to_numpy(),
    )
    return df


def load_dataset() -> Tuple[pd.DataFrame, str, List[str]]:
    """
    Return (prepared_dataframe, source_label, notes).
    Falls back to synthetic data if the CSV is missing or cannot be used.
    """
    notes: List[str] = []
    path = find_dataset_path()
    if path is not None:
        try:
            return prepare_data(_read_csv_safely(path)), path.name, notes
        except Exception as exc:  # never crash the app over a bad file
            notes.append(f"Could not use {path.name} ({exc}). Using synthetic sample data instead.")
    else:
        notes.append("No Nassau Candy CSV was found locally, so a synthetic sample dataset is in use.")
    return prepare_data(generate_synthetic_data()), "synthetic sample", notes


# ---------------------------------------------------------------------------
# Context: lead-time slope, factory load, and capacity
# ---------------------------------------------------------------------------
def estimate_lead_time_slope(df: pd.DataFrame) -> float:
    """Extra shipping days per additional road mile, estimated from history."""
    valid = df[["distance_mi", "shipping_days"]].dropna()
    if len(valid) < MIN_ROWS_FOR_SLOPE or valid["distance_mi"].std() == 0:
        return DEFAULT_DAYS_PER_MILE
    slope = float(np.polyfit(valid["distance_mi"], valid["shipping_days"], 1)[0])
    return max(slope, 0.0)


def build_context(df: pd.DataFrame) -> Dict:
    """Pre-compute the slope, current factory load, and capacity for each factory."""
    total_units = float(df["units"].sum())
    load_series = df.groupby("factory")["units"].sum()
    load = {f: float(load_series.get(f, 0.0)) for f in FACTORY_NAMES}
    fair_share = total_units / len(FACTORY_NAMES) if FACTORY_NAMES else 0.0
    capacity = {f: max(load[f], fair_share) * CAPACITY_HEADROOM for f in FACTORY_NAMES}
    return {"slope": estimate_lead_time_slope(df), "load": load, "capacity": capacity}


# ---------------------------------------------------------------------------
# Scenario evaluation
# ---------------------------------------------------------------------------
def evaluate_move(product_rows: pd.DataFrame, current_factory: str,
                  proposed_factory: str, ctx: Dict) -> Dict:
    """
    Compare making a product's volume at current_factory vs proposed_factory.

    Freight cost  = units x road miles x FREIGHT_COST_PER_UNIT_MILE
    Lead time     = observed shipping days + slope x (proposed miles - current miles)
    Margin        = (gross profit - freight) / sales
    """
    cust_lat = product_rows["cust_lat"].to_numpy(dtype=float)
    cust_lon = product_rows["cust_lon"].to_numpy(dtype=float)
    units = product_rows["units"].to_numpy(dtype=float)
    days = product_rows["shipping_days"].to_numpy(dtype=float)
    sales = float(product_rows["sales"].sum())
    gross_profit = float(product_rows["gross_profit"].sum())

    cur = FACTORIES[current_factory]
    new = FACTORIES[proposed_factory]
    dist_cur = road_miles(cur["lat"], cur["lon"], cust_lat, cust_lon)
    dist_new = road_miles(new["lat"], new["lon"], cust_lat, cust_lon)

    freight_cur = float(np.sum(units * dist_cur) * FREIGHT_COST_PER_UNIT_MILE)
    freight_new = float(np.sum(units * dist_new) * FREIGHT_COST_PER_UNIT_MILE)

    lead_cur = _safe_mean(days)
    lead_new = _safe_mean(np.maximum(days + ctx["slope"] * (dist_new - dist_cur), 1.0))

    margin_before = (gross_profit - freight_cur) / sales * 100 if sales else 0.0
    margin_after = (gross_profit - freight_new) / sales * 100 if sales else 0.0

    total_units = float(units.sum())
    base_load = ctx["load"].get(proposed_factory, 0.0)
    new_load = base_load if current_factory == proposed_factory else base_load + total_units
    capacity = ctx["capacity"].get(proposed_factory, 0.0)
    utilization = new_load / capacity if capacity > 0 else float("inf")

    avg_cur = _safe_mean(dist_cur)
    avg_new = _safe_mean(dist_new)
    return {
        "avg_distance_current_mi": avg_cur,
        "avg_distance_proposed_mi": avg_new,
        "distance_saved_mi": avg_cur - avg_new,
        "lead_time_current_days": lead_cur,
        "lead_time_proposed_days": lead_new,
        "lead_time_reduction_days": lead_cur - lead_new,
        "freight_cost_current_usd": freight_cur,
        "freight_cost_proposed_usd": freight_new,
        "projected_savings_usd": freight_cur - freight_new,
        "margin_before_pct": margin_before,
        "margin_after_pct": margin_after,
        "margin_uplift_pts": margin_after - margin_before,
        "capacity_utilization_pct": utilization * 100,
        "capacity_risk": _risk_label(utilization),
        "sales_usd": sales,
        "units": total_units,
    }


def build_scenarios(df: pd.DataFrame, ctx: Optional[Dict] = None) -> pd.DataFrame:
    """Evaluate every product against every factory. One row per product x factory."""
    ctx = ctx or build_context(df)
    rows = []
    for product_id, grp in df.groupby("product_id"):
        current = grp["factory"].mode().iloc[0]
        meta = {
            "product_id": product_id,
            "product_name": grp["product_name"].iloc[0],
            "division": grp["division"].iloc[0],
            "current_factory": current,
        }
        for proposed in FACTORY_NAMES:
            result = evaluate_move(grp, current, proposed, ctx)
            rows.append({**meta, "proposed_factory": proposed,
                         "is_current": proposed == current, **result})
    scenarios = pd.DataFrame(rows)
    if scenarios.empty:
        return scenarios
    scenarios["lead_time_ok"] = scenarios["lead_time_reduction_days"] >= -LEAD_TIME_TOLERANCE_DAYS
    scenarios["eligible"] = (
        (~scenarios["is_current"])
        & (scenarios["projected_savings_usd"] >= MIN_SAVINGS_USD)
        & (scenarios["capacity_risk"] != "HIGH")
        & scenarios["lead_time_ok"]
    )
    return scenarios


def recommend_reassignments(scenarios: pd.DataFrame) -> pd.DataFrame:
    """Best eligible destination per product, ranked by projected savings."""
    if scenarios.empty:
        return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)
    moves = scenarios[scenarios["eligible"]]
    if moves.empty:
        return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)
    best = (
        moves.sort_values("projected_savings_usd", ascending=False)
        .groupby("product_id", as_index=False)
        .head(1)
        .rename(columns={"proposed_factory": "recommended_factory"})
        .sort_values("projected_savings_usd", ascending=False)
        .reset_index(drop=True)
    )
    best.insert(0, "priority_rank", range(1, len(best) + 1))
    return best[RECOMMENDATION_COLUMNS].round(2)


# ---------------------------------------------------------------------------
# Executive summaries
# ---------------------------------------------------------------------------
def compute_kpis(df: pd.DataFrame) -> Dict:
    sales = float(df["sales"].sum())
    gross_profit = float(df["gross_profit"].sum())
    freight = float(np.sum(df["units"] * df["distance_mi"]) * FREIGHT_COST_PER_UNIT_MILE)
    return {
        "total_orders": int(df["order_id"].nunique()),
        "avg_lead_time_days": _safe_mean(df["shipping_days"].to_numpy(dtype=float)),
        "avg_shipping_distance_mi": _safe_mean(df["distance_mi"].to_numpy(dtype=float)),
        "gross_margin_pct": (gross_profit / sales * 100) if sales else 0.0,
        "logistics_cost_usd": freight,
        "net_margin_pct": ((gross_profit - freight) / sales * 100) if sales else 0.0,
        "total_sales_usd": sales,
    }


def regional_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("region").agg(
        orders=("order_id", "nunique"),
        avg_lead_time_days=("shipping_days", "mean"),
        avg_distance_mi=("distance_mi", "mean"),
        sales=("sales", "sum"),
        gross_profit=("gross_profit", "sum"),
    ).reset_index()
    grouped["gross_margin_pct"] = np.where(
        grouped["sales"] > 0, grouped["gross_profit"] / grouped["sales"] * 100, 0.0
    )
    return grouped.sort_values("avg_lead_time_days", ascending=False).round(2).reset_index(drop=True)


def factory_summary(df: pd.DataFrame, ctx: Dict) -> pd.DataFrame:
    rows = []
    for name in FACTORY_NAMES:
        sub = df[df["factory"] == name]
        capacity = ctx["capacity"][name]
        load = ctx["load"][name]
        rows.append({
            "factory": name,
            "location": FACTORIES[name]["location"],
            "lat": FACTORIES[name]["lat"],
            "lon": FACTORIES[name]["lon"],
            "products": int(sub["product_id"].nunique()),
            "units": float(sub["units"].sum()),
            "utilization_pct": (load / capacity * 100) if capacity > 0 else 0.0,
            "avg_distance_mi": _safe_mean(sub["distance_mi"].to_numpy(dtype=float)),
            "avg_lead_time_days": _safe_mean(sub["shipping_days"].to_numpy(dtype=float)),
        })
    return pd.DataFrame(rows).round(2)


def product_catalog(df: pd.DataFrame) -> pd.DataFrame:
    catalog = df.groupby("product_id").agg(
        product_name=("product_name", "first"),
        division=("division", "first"),
        current_factory=("factory", lambda s: s.mode().iloc[0]),
        orders=("order_id", "nunique"),
        units=("units", "sum"),
    ).reset_index()
    return catalog.sort_values("product_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# ML: shipping (lead-time) duration model
# ---------------------------------------------------------------------------
def _build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), MODEL_CATEGORICAL),
            ("num", "passthrough", MODEL_NUMERIC),
        ]
    )
    return Pipeline([
        ("prep", preprocess),
        ("rf", RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                     random_state=42, n_jobs=-1)),
    ])


def train_lead_time_model(df: pd.DataFrame) -> Tuple[Pipeline, Dict]:
    data = df.dropna(subset=["shipping_days"])
    if len(data) < 50:
        raise ValueError("at least 50 order lines with shipping_days are needed to train the model")
    X = data[MODEL_FEATURES]
    y = data["shipping_days"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    holdout = _build_pipeline()
    holdout.fit(X_train, y_train)
    preds = holdout.predict(X_test)
    metrics = {
        "mae_days": float(mean_absolute_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
        "rows": int(len(data)),
    }

    final_model = _build_pipeline()
    final_model.fit(X, y)
    return final_model, metrics


def load_or_train_model(df: pd.DataFrame, path: Path = MODEL_PATH) -> Tuple[Pipeline, Dict, str]:
    """Load shipping_duration_model.pkl if present and valid, otherwise train and save it."""
    if path.exists():
        try:
            bundle = joblib.load(path)
            return bundle["model"], bundle["metrics"], "loaded"
        except Exception:
            pass  # unreadable or outdated file: retrain below
    model, metrics = train_lead_time_model(df)
    try:
        joblib.dump({"model": model, "metrics": metrics}, path)
    except OSError:
        pass  # read-only environment: keep the in-memory model
    return model, metrics, "trained"


def predict_lead_time(model: Pipeline, ship_mode: str, region: str, state: str,
                      division: str, factory: str, units: float) -> float:
    row = pd.DataFrame([{
        "ship_mode": ship_mode,
        "region": region,
        "state": state,
        "division": division,
        "factory": factory,
        "distance_mi": distance_factory_to_state(factory, state),
        "units": float(units),
    }])
    return float(model.predict(row[MODEL_FEATURES])[0])


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------
def main() -> None:
    df, source, notes = load_dataset()
    for note in notes:
        print(f"[warning] {note}")
    print(f"Loaded {len(df):,} order lines from: {source}")

    ctx = build_context(df)
    kpis = compute_kpis(df)
    print("\n=== Current state ===")
    print(f"Total orders:              {kpis['total_orders']:,}")
    print(f"Avg lead time (days):      {kpis['avg_lead_time_days']:.2f}")
    print(f"Avg shipping distance (mi): {kpis['avg_shipping_distance_mi']:,.0f}")
    print(f"Gross margin %:            {kpis['gross_margin_pct']:.2f}")
    print(f"Net margin % (after freight): {kpis['net_margin_pct']:.2f}")
    print(f"Logistics cost (USD):      {kpis['logistics_cost_usd']:,.2f}")

    scenarios = build_scenarios(df, ctx)
    recs = recommend_reassignments(scenarios)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    recs.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {len(recs)} recommended reassignment(s) to {OUTPUT_CSV}")
    if not recs.empty:
        print(f"Total projected savings: ${recs['projected_savings_usd'].sum():,.2f}")
        print(recs[["priority_rank", "product_name", "current_factory",
                    "recommended_factory", "projected_savings_usd"]].to_string(index=False))

    _, metrics, status = load_or_train_model(df)
    print(f"\nLead-time model {status}: MAE {metrics['mae_days']:.2f} days, R² {metrics['r2']:.3f}")


if __name__ == "__main__":
    main()
