"""Turn order history into model inputs.

Each output row means: "standing at the end of `date`, predict the orders `horizon` days later".
Inputs only use what was known on `date`, so testing on the past is a fair test.
"""

import pandas as pd

from ml_project.config import Settings

SERIES = ["vendor_id", "item_id"]
FEATURES = [
    "orders_last_day",
    "orders_mean_7",
    "orders_mean_28",
    "orders_mean_56",
    "inventory_units",
    "horizon",
    "same_weekday_last",
    "same_weekday_mean_4",
    "day_of_week",
    "month",
]


def fill_calendar(orders: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Give every vendor-item pair one row per day, and add `demand` (empty when unknown)."""
    calendar = pd.DataFrame({"date": pd.date_range(orders["date"].min(), orders["date"].max())})
    first = orders.groupby(SERIES, as_index=False).agg(first_date=("date", "min"))
    days = first.merge(calendar, how="cross").query("date >= first_date")
    days = days.merge(orders, on=[*SERIES, "date"], how="left")
    days = days.sort_values([*SERIES, "date"], ignore_index=True)

    days["inventory_units"] = days.groupby(SERIES)["inventory_units"].ffill()
    days["demand"] = days["order_quantity"]
    if settings.missing_day_means_zero_orders:
        days["demand"] = days["demand"].fillna(0)
    if settings.ignore_out_of_stock_days:
        out_of_stock = (days["inventory_units"] == 0) & (days["demand"] == 0)
        days["demand"] = days["demand"].mask(out_of_stock)
    return days


def build_features(orders: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """`actual` is the real demand on `target_date`; it is empty for future dates."""
    days = fill_calendar(orders, settings)
    demand = days.groupby(SERIES)["demand"]
    days["orders_last_day"] = days["demand"]
    for window in (7, 28, 56):
        # Rows are sorted by series, so the results line up by position.
        days[f"orders_mean_{window}"] = demand.rolling(window, min_periods=1).mean().to_numpy()

    frames = []
    for horizon in range(1, settings.horizon + 1):
        # Days back from `date` to the latest day with the same weekday as the target.
        back = -horizon % 7
        same_weekday = pd.concat([demand.shift(back + 7 * week) for week in range(4)], axis=1)
        target_date = days["date"] + pd.Timedelta(days=horizon)
        frames.append(
            days.assign(
                horizon=horizon,
                target_date=target_date,
                same_weekday_last=same_weekday.iloc[:, 0],
                same_weekday_mean_4=same_weekday.mean(axis=1),
                day_of_week=target_date.dt.dayofweek,
                month=target_date.dt.month,
                actual=demand.shift(-horizon),
            )
        )
    rows = pd.concat(frames, ignore_index=True)
    rows[FEATURES] = rows[FEATURES].astype("float64")
    return rows
