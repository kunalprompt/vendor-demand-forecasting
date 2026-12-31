# Vendor Demand Forecasting

Predicts how many orders each vendor will get for each item on each of the next 7 days, so vendors
can stock what is likely to sell.

## How it works

```mermaid
flowchart LR
    A["Order history"] --> B["Check the data"]
    B --> C["Test on past weeks"]
    C --> D["Use the best method"]
    D --> E["7-day forecast"]
```

1. **Check the data.** Missing values, negative numbers or duplicate days stop the run, because bad
   data gives wrong forecasts.
2. **Test on past weeks.** The machine learning model predicts three past 28-day periods without
   seeing them. Two simple methods do the same: the 28-day average and the same weekday last week.
3. **Use the best method.** The one with the lowest error makes the forecast, so the model is only
   used when it beats the simple methods.

One command does all of this, and every run is recorded in MLflow.

## Run it

Use Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
make install
make sample      # creates data/raw/sample.csv with made-up orders
make pipeline    # writes data/processed/forecasts.csv
```

For your own data, use `make pipeline INPUT=path/to/orders.csv`. It needs one row per vendor, item
and day, at least 140 days of history, and these columns:

```text
vendor_id,date,item_id,inventory_units,order_quantity
V001,2026-01-01,I001,120,14
```

Other commands: `make mlflow-ui` shows past runs at http://127.0.0.1:5001, and `make test` runs the
checks. The files in `data/` are made up and saved in Git, so do not commit real vendor data there.

## Read the results

Each run prints a table with one row per method:

- **`error`**: total miss divided by total orders. 0.25 means forecasts were off by 25%.
- **`bias`**: above 0 means forecasts are too high, below 0 too low.

The forecast file has one row per vendor, item and day. `expected_orders` is an average, so it can
have decimals, and you can add rows up to get weekly or vendor totals.

## Deploy to Databricks

You need the [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html), a workspace
with Unity Catalog and serverless jobs, and your orders in a table.

1. Put your table names in the `variables` section of [databricks.yml](databricks.yml).
2. With the virtual environment active, run:

```bash
databricks auth login --host https://<your-workspace>
databricks bundle deploy
databricks bundle run forecast_demand
```

This is a trial version with the schedule off. To run it every day, use
`databricks bundle deploy -t prod`.

## Files

| File | Purpose |
| :--- | :--- |
| [pipeline.py](src/ml_project/pipeline.py) | Runs all the steps. Start reading here |
| [config.py](src/ml_project/config.py) | Settings, checked with Pydantic |
| [data.py](src/ml_project/data.py) | Reads, checks (Great Expectations) and writes data |
| [features.py](src/ml_project/features.py) | Turns order history into model inputs |
| [model.py](src/ml_project/model.py) | Trains and tests the model |
| [sample_data.py](src/ml_project/sample_data.py) | Creates made-up orders |
| [databricks.yml](databricks.yml) | The Databricks job |

## Good to know

- A day with no row counts as zero orders. A day with no stock and no orders is ignored, because
  real demand is unknown. Both can be changed in [config.py](src/ml_project/config.py).
- The latest day in the data should be complete, or the forecast will be too low.
- Prices, promotions and holidays are not in the data, so the model cannot predict their effects.
