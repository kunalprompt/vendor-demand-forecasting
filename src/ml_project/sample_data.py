"""Make-believe order history for tests and for trying the project."""

from pathlib import Path

import numpy as np
import pandas as pd


def make_sample_data(
    n_vendors: int = 5, n_items: int = 8, n_days: int = 400, seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    yearly = 1 + 0.25 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365)
    frames = []
    for vendor in range(n_vendors):
        for item in range(n_items):
            base = rng.lognormal(mean=2, sigma=0.8)
            weekly = rng.normal(1, 0.1, 7) + np.array([0, 0, 0, 0, 0.2, 0.5, 0.4])
            trend = 1 + rng.uniform(-0.3, 0.5) * np.arange(n_days) / n_days
            demand = rng.poisson(base * weekly[dates.dayofweek] * yearly * trend)

            # inventory_units is the stock at the start of the day; orders are capped by it.
            inventory = np.empty(n_days)
            orders = np.empty(n_days)
            stock = base * 14
            for day in range(n_days):
                if day % 14 == 0:
                    stock = max(stock, np.round(base * rng.uniform(11, 22)))
                inventory[day] = np.floor(stock)
                orders[day] = min(demand[day], inventory[day])
                stock -= orders[day]
            frames.append(
                pd.DataFrame(
                    {
                        "vendor_id": f"V{vendor:03d}",
                        "date": dates,
                        "item_id": f"I{item:03d}",
                        "inventory_units": inventory.astype(int),
                        "order_quantity": orders.astype(int),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    make_sample_data().to_csv("data/raw/sample.csv", index=False)
