import mlflow
import numpy as np
import pandas as pd
import pytest

from ml_project import model as model_module
from ml_project import pipeline
from ml_project.config import Settings
from ml_project.data import FORECAST_RULES, check, clean_orders, read_orders
from ml_project.features import FEATURES, SERIES, build_features, fill_calendar
from ml_project.sample_data import make_sample_data

SETTINGS = Settings(input="in.csv", output="out.csv")
START = pd.Timestamp("2025-01-01")


def make_orders(quantities, inventory=100, dates=None, **overrides) -> pd.DataFrame:
    dates = pd.date_range(START, periods=len(quantities)) if dates is None else dates
    columns = {
        "vendor_id": "V1",
        "date": dates,
        "item_id": "I1",
        "inventory_units": inventory,
        "order_quantity": quantities,
    }
    return pd.DataFrame(columns | overrides)


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return clean_orders(make_sample_data(n_vendors=2, n_items=4, n_days=200))


# Settings


@pytest.mark.parametrize("bad", [{"input": "a.xlsx"}, {"output": "a.b"}, {"horizon": 0}, {"x": 1}])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        Settings(**({"input": "main.sales.orders", "output": "out.csv"} | bad))


# Data checks


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (make_orders([1]).drop(columns="item_id"), "Missing columns"),
        (make_orders([]), "empty"),
        (make_orders([-1]), r"order_quantity\): 1 rows"),
        (make_orders([1], vendor_id=None), r"vendor_id\): 1 rows"),
        (make_orders([1, 1], dates=[START, START]), "unique"),
    ],
)
def test_bad_orders_are_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        clean_orders(raw)


def test_missing_inventory_is_allowed():
    assert clean_orders(make_orders([1], inventory=None))["inventory_units"].isna().all()


def test_ids_keep_leading_zeros(tmp_path):
    path = str(tmp_path / "orders.csv")
    make_orders([1], vendor_id="007").to_csv(path, index=False)
    assert read_orders(path)["vendor_id"].tolist() == ["007"]


def test_bad_forecasts_are_rejected():
    forecast = {"vendor_id": "V", "item_id": "I", "forecast_date": START, "expected_orders": -1.0}
    with pytest.raises(ValueError, match="expected_orders"):
        check(pd.DataFrame([forecast]), FORECAST_RULES)


# Features


def test_features_point_at_the_right_days():
    # Orders equal the day number, so expected values can be read off directly.
    settings = SETTINGS.model_copy(update={"horizon": 10})
    rows = build_features(clean_orders(make_orders(np.arange(60))), settings)
    row = rows[rows["date"] == START + pd.Timedelta(days=40)].set_index("horizon")
    assert row["actual"].tolist() == list(range(41, 51))
    # Day 48 uses day 34, because day 41 is still in the future.
    assert row.loc[[1, 7, 8], "same_weekday_last"].tolist() == [34, 40, 34]
    assert row.loc[1, "same_weekday_mean_4"] == np.mean([34, 27, 20, 13])
    assert row.loc[1, "orders_mean_7"] == np.mean(range(34, 41))


def test_features_do_not_use_the_future_or_other_items(sample):
    day = sample["date"].max() - pd.Timedelta(days=30)
    changed = sample.copy()
    others = (changed["date"] > day) | (changed["item_id"] != "I001")
    changed.loc[others, ["order_quantity", "inventory_units"]] = 9999.0

    def past_features(orders):
        rows = build_features(orders, SETTINGS)
        rows = rows[(rows["date"] <= day) & (rows["item_id"] == "I001")]
        return rows[[*SERIES, "date", *FEATURES]]

    pd.testing.assert_frame_equal(past_features(sample), past_features(changed))


def test_out_of_stock_and_missing_days():
    dates = [START, START + pd.Timedelta(days=1), START + pd.Timedelta(days=3)]
    orders = clean_orders(make_orders([5, 0, 7], inventory=[10, 0, 8], dates=dates))
    # Day 2 is out of stock; day 3 has no row, and stock is still 0.
    assert fill_calendar(orders, SETTINGS)["demand"].isna().tolist() == [False, True, True, False]
    literal = SETTINGS.model_copy(update={"ignore_out_of_stock_days": False})
    assert fill_calendar(orders, literal)["demand"].tolist() == [5, 0, 0, 7]


# Model


def test_backtest_trains_only_on_the_past(sample, monkeypatch):
    trained_until = []
    real_train = model_module.train

    def spy(rows):
        trained_until.append(rows["target_date"].max())
        return real_train(rows)

    monkeypatch.setattr(model_module, "train", spy)
    results = model_module.backtest(build_features(sample, SETTINGS))
    assert len(trained_until) == 3
    for start in trained_until:
        period = results[(results["date"] >= start)]
        assert (period["target_date"] > start).all()
    assert results["target_date"].min() > min(trained_until)
    assert not results.duplicated([*SERIES, "date", "target_date"]).any()
    assert model_module.score(results)["error"].idxmin() == "model"


def test_scores():
    results = pd.DataFrame(
        {
            "vendor_id": ["A", "B"],
            "actual": [10.0, 30.0],
            "model": [8.0, 30.0],
            "average_28_days": [10.0, 40.0],
            "same_weekday_last_week": [0.0, 0.0],
        }
    )
    scores = model_module.score(results)
    assert scores["error"].tolist() == pytest.approx([0.05, 0.25, 1.0])
    assert scores["bias"].tolist() == pytest.approx([-0.05, 0.25, -1.0])
    by_vendor = model_module.score_by_vendor(results)
    assert by_vendor["model"].tolist() == pytest.approx([0.2, 0.0])


def test_short_history_is_rejected():
    with pytest.raises(ValueError, match="140 days"):
        model_module.backtest(build_features(clean_orders(make_orders([1] * 100)), SETTINGS))


# Whole pipeline


@pytest.mark.parametrize("winner", ["model", "average_28_days"])
def test_pipeline(sample, tmp_path, monkeypatch, winner):
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    if winner != "model":  # pretend a simple method won the test
        fake = pd.DataFrame({"error": [0.3, 0.2]}, index=["model", winner])
        monkeypatch.setattr(pipeline, "score", lambda results: fake)
    sample.to_parquet("orders.parquet")
    settings = Settings(input="orders.parquet", output="out/forecasts.csv", horizon=3)
    pipeline.run(settings)

    forecasts = pd.read_csv("out/forecasts.csv", parse_dates=["forecast_date"])
    assert len(forecasts) == 2 * 4 * 3
    assert forecasts["forecast_date"].min() == sample["date"].max() + pd.Timedelta(days=1)
    assert (forecasts["method"] == winner).all()

    (run,) = mlflow.search_runs(experiment_names=[settings.experiment], output_format="list")
    assert run.data.tags["method"] == winner
    logged = mlflow.sklearn.load_model(f"models:/{run.outputs.model_outputs[0].model_id}")
    if winner == "model":
        today = build_features(sample, settings).query("date == date.max()")
        expected = np.sort(logged.predict(today[FEATURES]).round(2))
        assert np.sort(forecasts["expected_orders"]) == pytest.approx(expected)
