import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

def generate_plant_data(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    temp_c = rng.uniform(320, 460, n)
    pressure_bar = rng.uniform(15, 45, n)
    feed_purity = rng.uniform(0.85, 0.99, n)
    energy_cost = rng.uniform(45, 110, n)
    product_price = rng.uniform(850, 1350, n)

    yield_pct = np.clip(
        78 + 0.25 * (pressure_bar - 15) + 18 * (feed_purity - 0.85)
        - 0.0045 * (temp_c - 405) ** 2 + rng.normal(0, 1.2, n),
        40, 98
    )
    throughput = 10.0
    revenue = throughput * (yield_pct / 100) * product_price
    opex = (throughput * 520) + (0.18 * temp_c + 1.4 * pressure_bar) * (energy_cost / 50)
    net_margin_hr = revenue - opex

    return pd.DataFrame({
        "temp_c": temp_c, "pressure_bar": pressure_bar, "feed_purity": feed_purity,
        "energy_cost": energy_cost, "product_price": product_price,
        "yield_pct": yield_pct, "net_margin_hr": net_margin_hr
    })

def train_surrogate_models(df: pd.DataFrame):
    features = ["temp_c", "pressure_bar", "feed_purity", "energy_cost", "product_price"]
    yield_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(df[features], df["yield_pct"])
    margin_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(df[features], df["net_margin_hr"])
    return yield_model, margin_model

