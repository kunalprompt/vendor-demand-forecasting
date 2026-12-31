"""Train the model and test it on the past against two simple methods."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ml_project.features import FEATURES

METHODS = ["model", "average_28_days", "same_weekday_last_week"]
TEST_PERIODS = 3
TEST_DAYS = 28
MIN_TRAIN_DAYS = 56


def train(rows: pd.DataFrame) -> HistGradientBoostingRegressor:
    """Fit one model for all vendors and items. Poisson loss suits counts such as orders."""
    known = rows.dropna(subset="actual")
    model = HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.05,
        max_iter=300,
        min_samples_leaf=50,
        early_stopping=False,
        random_state=42,
    )
    return model.fit(known[FEATURES], known["actual"])


def predict(model, rows: pd.DataFrame) -> pd.DataFrame:
    """One column of predictions per method."""
    return pd.DataFrame(
        {
            "model": model.predict(rows[FEATURES]),
            "average_28_days": rows["orders_mean_28"].fillna(0),
            "same_weekday_last_week": rows["same_weekday_last"].fillna(0),
        }
    )


def backtest(rows: pd.DataFrame) -> pd.DataFrame:
    """Predict the last three 28-day periods, each time training only on earlier days."""
    last = rows["date"].max()
    found = (last - rows["date"].min()).days + 1
    needed = TEST_PERIODS * TEST_DAYS + MIN_TRAIN_DAYS
    if found < needed:
        raise ValueError(f"At least {needed} days of history are needed, found {found}")

    known = rows.dropna(subset="actual")
    results = []
    for period in range(TEST_PERIODS, 0, -1):
        start = last - pd.Timedelta(days=TEST_DAYS * period)
        end = start + pd.Timedelta(days=TEST_DAYS)
        model = train(known[known["target_date"] <= start])
        test = known[(known["date"] >= start) & (known["target_date"] <= end)]
        info = test[["vendor_id", "item_id", "date", "target_date", "actual"]]
        results.append(info.join(predict(model, test)))
    return pd.concat(results, ignore_index=True)


def score(results: pd.DataFrame) -> pd.DataFrame:
    """error = total miss / total orders. bias above 0 means forecasts are too high."""
    miss = results[METHODS].sub(results["actual"], axis=0)
    total = results["actual"].sum()
    return pd.DataFrame({"error": miss.abs().sum() / total, "bias": miss.sum() / total})


def score_by_vendor(results: pd.DataFrame) -> pd.DataFrame:
    """The `error` of each method, per vendor."""
    miss = results[METHODS].sub(results["actual"], axis=0).abs()
    by_vendor = results["vendor_id"]
    totals = results["actual"].groupby(by_vendor).sum()
    return miss.groupby(by_vendor).sum().div(totals, axis=0)
