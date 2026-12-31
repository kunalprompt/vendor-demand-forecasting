"""Read, check and write data. Locations are CSV/Parquet files or Databricks tables."""

import os
from pathlib import Path

os.environ.setdefault("GX_ANALYTICS_ENABLED", "false")  # do not send usage statistics

import great_expectations as gx  # noqa: E402
import great_expectations.expectations as gxe  # noqa: E402
import pandas as pd  # noqa: E402

COLUMNS = ["vendor_id", "item_id", "date", "inventory_units", "order_quantity"]

ORDER_RULES = [
    gxe.ExpectColumnValuesToNotBeNull(column="vendor_id"),
    gxe.ExpectColumnValuesToNotBeNull(column="item_id"),
    gxe.ExpectColumnValuesToNotBeNull(column="date"),
    gxe.ExpectColumnValuesToNotBeNull(column="order_quantity"),
    gxe.ExpectColumnValuesToBeBetween(column="order_quantity", min_value=0),
    gxe.ExpectColumnValuesToBeBetween(column="inventory_units", min_value=0),
    gxe.ExpectCompoundColumnsToBeUnique(column_list=["vendor_id", "item_id", "date"]),
]
FORECAST_RULES = [
    gxe.ExpectColumnValuesToNotBeNull(column="expected_orders"),
    gxe.ExpectColumnValuesToBeBetween(column="expected_orders", min_value=0),
    gxe.ExpectCompoundColumnsToBeUnique(column_list=["vendor_id", "item_id", "forecast_date"]),
]


def check(df: pd.DataFrame, rules: list) -> None:
    """Raise an error listing every Great Expectations rule that the data breaks."""
    context = gx.get_context(mode="ephemeral")
    context.variables.progress_bars = {"globally": False}
    asset = context.data_sources.add_pandas("pandas").add_dataframe_asset("data")
    batch = asset.add_batch_definition_whole_dataframe("all").get_batch({"dataframe": df})
    problems = []
    for result in batch.validate(gx.ExpectationSuite(name="rules", expectations=rules)).results:
        if not result.success:
            rule = result.expectation_config
            columns = rule.kwargs.get("column") or ", ".join(rule.kwargs["column_list"])
            count = result.result.get("unexpected_count")
            problems.append(f"{rule.type} ({columns}): {count} rows")
    if problems:
        raise ValueError("Data checks failed: " + "; ".join(problems))


def clean_orders(raw: pd.DataFrame) -> pd.DataFrame:
    """Fix column types, check the data and sort it."""
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing or raw.empty:
        raise ValueError(f"Missing columns: {missing}" if missing else "Input data is empty")
    df = raw[COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    for col in ("inventory_units", "order_quantity"):
        df[col] = pd.to_numeric(df[col]).astype("float64")
    check(df, ORDER_RULES)
    df[["vendor_id", "item_id"]] = df[["vendor_id", "item_id"]].astype(str)
    return df.sort_values(["vendor_id", "item_id", "date"], ignore_index=True)


def _spark():
    from pyspark.sql import SparkSession  # only installed on Databricks

    return SparkSession.builder.getOrCreate()


def read_orders(location: str) -> pd.DataFrame:
    if location.endswith(".csv"):
        # Read IDs as text so "007" keeps its zeros.
        raw = pd.read_csv(location, dtype={"vendor_id": str, "item_id": str})
    elif location.endswith(".parquet"):
        raw = pd.read_parquet(location)
    else:
        raw = _spark().read.table(location).toPandas()
    return clean_orders(raw)


def write_forecasts(forecasts: pd.DataFrame, location: str) -> None:
    """Files are overwritten. Tables keep past forecasts; a re-run replaces the same day's."""
    check(forecasts, FORECAST_RULES)
    if location.endswith((".csv", ".parquet")):
        Path(location).parent.mkdir(parents=True, exist_ok=True)
        if location.endswith(".csv"):
            forecasts.to_csv(location, index=False)
        else:
            forecasts.to_parquet(location, index=False)
        return

    dates = {c: forecasts[c].dt.date for c in ("data_through", "forecast_date")}
    writer = _spark().createDataFrame(forecasts.assign(**dates)).write
    if _spark().catalog.tableExists(location):
        same_day = f"data_through = '{dates['data_through'].iloc[0]}'"
        writer = writer.mode("overwrite").option("replaceWhere", same_day)
    writer.saveAsTable(location)
