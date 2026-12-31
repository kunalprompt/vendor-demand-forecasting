"""The whole project in one place: read orders, test, train, forecast, save."""

import argparse

import mlflow
import pandas as pd

from ml_project.config import Settings
from ml_project.data import read_orders, write_forecasts
from ml_project.features import FEATURES, build_features
from ml_project.model import backtest, predict, score, score_by_vendor, train


def run(settings: Settings) -> pd.DataFrame:
    mlflow.set_experiment(settings.experiment)
    with mlflow.start_run():
        mlflow.log_params(settings.model_dump())

        # 1. Read and check the orders, then build the model inputs.
        orders = read_orders(settings.input)
        rows = build_features(orders, settings)

        # 2. Test on the past and pick the method with the lowest error.
        results = backtest(rows)
        scores, vendors = score(results), score_by_vendor(results)
        best = scores["error"].idxmin()
        print(f"\nTest on past data (lower error is better):\n{scores.round(3)}")
        print(f"\nError by vendor:\n{vendors.round(3)}\n\nForecasting with: {best}")

        # 3. Train on all history and forecast from the latest day.
        model = train(rows)
        today = rows[rows["date"] == rows["date"].max()]
        forecasts = pd.DataFrame(
            {
                "vendor_id": today["vendor_id"],
                "item_id": today["item_id"],
                "data_through": today["date"],
                "forecast_date": today["target_date"],
                "expected_orders": predict(model, today)[best].round(2),
                "method": best,
            }
        ).sort_values(["vendor_id", "item_id", "forecast_date"], ignore_index=True)
        write_forecasts(forecasts, settings.output)
        print(f"Wrote {len(forecasts)} forecasts to {settings.output}")

        # 4. Record the scores and the model in MLflow.
        mlflow.set_tag("method", best)
        for method, row in scores.iterrows():
            mlflow.log_metrics({f"{method}_{name}": value for name, value in row.items()})
        mlflow.log_text(vendors.to_csv(), "error_by_vendor.csv")
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=rows[FEATURES].head(3),
            # MLflow asks us to confirm that we trust this scikit-learn class.
            skops_trusted_types=[
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
            ],
        )
    return forecasts


def main() -> None:
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
    parser.add_argument("--input", required=True, help=".csv/.parquet file or catalog.schema.table")
    parser.add_argument("--output", required=True, help="same formats as --input")
    parser.add_argument("--horizon", help="days ahead to forecast (default 7)")
    parser.add_argument("--experiment", help="MLflow experiment name")
    run(Settings(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
